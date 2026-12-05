#!/usr/bin/env python3
"""Nested-CV validated Caruana Greedy, SLSQP Convex & L2-Shrunk Simplex Ensembling CLI.

Automatically filters out diverged/non-finite base models before optimization so a
single broken contender (e.g. an uncentered DART or PseudoHuber blowup) can never
poison gradient-based blending.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import log_loss, mean_absolute_error, roc_auc_score, root_mean_squared_error


def eval_metric(y_true: np.ndarray, y_pred: np.ndarray, metric: str) -> float:
  """Return scalar loss (always lower is better; AUC is negated internally)."""
  if not np.all(np.isfinite(y_pred)):
    return 1e12
  if metric == "rmse":
    return float(root_mean_squared_error(y_true, y_pred))
  if metric == "mae":
    return float(mean_absolute_error(y_true, y_pred))
  if metric == "logloss":
    return float(log_loss(y_true, np.clip(y_pred, 1e-7, 1.0 - 1e-7)))
  if metric == "auc":
    return -float(roc_auc_score(y_true, y_pred))
  raise ValueError(f"Unsupported metric: {metric}")


def healthy_model_mask(P: np.ndarray, y_true: np.ndarray, metric: str, max_loss_ratio: float = 2.5) -> np.ndarray:
  """Return boolean mask of non-diverged models safe to enter simplex optimization."""
  n_models = P.shape[1]
  losses = np.array([
      eval_metric(y_true, P[:, i], metric) if np.all(np.isfinite(P[:, i])) else np.inf
      for i in range(n_models)
  ])
  finite_mask = np.isfinite(losses) & (losses < 1e9)
  if not np.any(finite_mask):
    return np.ones(n_models, dtype=bool)
  if metric == "auc":
    # Negated AUC: keep models better than random (-0.50)
    mask = finite_mask & (losses < -0.50)
  else:
    med_loss = float(np.median(losses[finite_mask]))
    const_loss = eval_metric(y_true, np.full_like(y_true, float(np.mean(y_true)), dtype=float), metric)
    cap = max(max_loss_ratio * med_loss, 1.5 * const_loss)
    mask = finite_mask & (losses <= cap)
  if not np.any(mask):
    best_i = int(np.argmin(losses))
    mask = np.zeros(n_models, dtype=bool)
    mask[best_i] = True
  return mask


def caruana_greedy(P: np.ndarray, y_true: np.ndarray, metric: str, n_steps: int = 120) -> np.ndarray:
  """Caruana et al. forward greedy ensemble selection with replacement."""
  n_models = P.shape[1]
  mask = healthy_model_mask(P, y_true, metric)
  idx = np.where(mask)[0]
  Ph = P[:, idx]
  k = Ph.shape[1]

  best_i = int(np.argmin([eval_metric(y_true, Ph[:, i], metric) for i in range(k)]))
  counts = np.zeros(k, dtype=float)
  counts[best_i] = 1.0
  running = Ph[:, best_i].copy()
  best_counts = counts.copy()
  best_loss = eval_metric(y_true, running, metric)

  for step in range(2, n_steps + 1):
    losses = [eval_metric(y_true, (running + Ph[:, i]) / step, metric) for i in range(k)]
    chosen = int(np.argmin(losses))
    counts[chosen] += 1.0
    running = running + Ph[:, chosen]
    if losses[chosen] < best_loss:
      best_loss = losses[chosen]
      best_counts = counts.copy()

  w_full = np.zeros(n_models, dtype=float)
  w_full[idx] = best_counts / best_counts.sum()
  return w_full


def slsqp_simplex(P: np.ndarray, y_true: np.ndarray, metric: str, l2_reg: float = 0.0) -> np.ndarray:
  """Simplex-constrained non-negative convex optimization (with optional L2 shrinkage toward uniform)."""
  n_models = P.shape[1]
  mask = healthy_model_mask(P, y_true, metric)
  idx = np.where(mask)[0]
  Ph = P[:, idx]
  k = Ph.shape[1]
  u = np.ones(k) / k

  def obj(w):
    loss = eval_metric(y_true, Ph @ w, metric)
    if l2_reg > 0.0:
      loss += l2_reg * float(np.sum((w - u) ** 2))
    return loss

  res = minimize(
      obj,
      u,
      method="SLSQP",
      bounds=[(0.0, 1.0)] * k,
      constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
      options={"ftol": 1e-10, "maxiter": 500},
  )
  wh = np.clip(res.x, 0.0, 1.0)
  wh = wh / max(wh.sum(), 1e-12)
  w_full = np.zeros(n_models, dtype=float)
  w_full[idx] = wh
  return w_full


def _fit_weights(P: np.ndarray, y_true: np.ndarray, metric: str, method: str, l2_reg: float = 0.002) -> np.ndarray:
  if method == "caruana":
    return caruana_greedy(P, y_true, metric)
  if method == "slsqp":
    return slsqp_simplex(P, y_true, metric, l2_reg=0.0)
  if method == "slsqp_l2":
    return slsqp_simplex(P, y_true, metric, l2_reg=l2_reg)
  raise ValueError(f"Unsupported method: {method}. Choose 'caruana', 'slsqp', or 'slsqp_l2'.")


def nested_cv_blend(
    P: np.ndarray,
    y_true: np.ndarray,
    folds: np.ndarray,
    metric: str,
    method: str = "slsqp",
    l2_reg: float = 0.002,
):
  """Evaluate ensemble method strictly out-of-fold via nested CV (with diverged-model guarding)."""
  nested_oof = np.zeros_like(y_true, dtype=float)
  for f in np.unique(folds):
    tr, va = folds != f, folds == f
    w_f = _fit_weights(P[tr], y_true[tr], metric, method, l2_reg=l2_reg)
    nested_oof[va] = P[va] @ w_f
  full_w = _fit_weights(P, y_true, metric, method, l2_reg=l2_reg)
  score = eval_metric(y_true, nested_oof, metric)
  return full_w, nested_oof, (-score if metric == "auc" else score)


def main():
  parser = argparse.ArgumentParser(description="Run nested-CV Caruana, SLSQP & L2-Shrunk Simplex ensembles.")
  parser.add_argument("--oof-dir", required=True, help="Directory with oof_*.npy files")
  parser.add_argument("--y-true", required=True, help="Path to y_true.npy")
  parser.add_argument("--folds", required=True, help="Path to cv_folds.npy")
  parser.add_argument("--metric", default="rmse", choices=["rmse", "mae", "logloss", "auc"])
  parser.add_argument("--l2-reg", type=float, default=0.002, help="L2 shrinkage for slsqp_l2")
  parser.add_argument("--exclude", nargs="*", default=["oof_baseline.npy"], help="OOF filenames to exclude")
  args = parser.parse_args()

  oof_dir = Path(args.oof_dir)
  y_true = np.load(args.y_true)
  folds = np.load(args.folds)

  files = sorted([p for p in oof_dir.glob("oof_*.npy") if p.name not in set(args.exclude)])
  names = [p.stem.replace("oof_", "") for p in files]
  P = np.column_stack([np.load(p) for p in files])
  mask = healthy_model_mask(P, y_true, args.metric)
  dropped = [n for n, ok in zip(names, mask) if not ok]

  w_car, _, sc_car = nested_cv_blend(P, y_true, folds, args.metric, method="caruana")
  w_slsqp, _, sc_slsqp = nested_cv_blend(P, y_true, folds, args.metric, method="slsqp")
  w_l2, _, sc_l2 = nested_cv_blend(P, y_true, folds, args.metric, method="slsqp_l2", l2_reg=args.l2_reg)

  result = {
      "metric": args.metric,
      "n_models": len(names),
      "auto_excluded_diverged": dropped,
      "caruana_nested_cv": sc_car,
      "caruana_weights": {n: round(float(w), 4) for n, w in zip(names, w_car) if w >= 0.005},
      "slsqp_nested_cv": sc_slsqp,
      "slsqp_weights": {n: round(float(w), 4) for n, w in zip(names, w_slsqp) if w >= 0.005},
      "slsqp_l2_nested_cv": sc_l2,
      "slsqp_l2_weights": {n: round(float(w), 4) for n, w in zip(names, w_l2) if w >= 0.005},
  }
  print(json.dumps(result, indent=2))


if __name__ == "__main__":
  main()
