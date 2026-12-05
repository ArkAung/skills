#!/usr/bin/env python3
"""Nested-CV validated Caruana Greedy Hill-Climbing & Convex SLSQP Ensembling CLI."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import log_loss, mean_absolute_error, roc_auc_score, root_mean_squared_error


def eval_metric(y_true: np.ndarray, y_pred: np.ndarray, metric: str) -> float:
  """Return scalar loss (always lower is better; AUC is negated internally)."""
  if metric == "rmse":
    return float(root_mean_squared_error(y_true, y_pred))
  if metric == "mae":
    return float(mean_absolute_error(y_true, y_pred))
  if metric == "logloss":
    return float(log_loss(y_true, np.clip(y_pred, 1e-7, 1.0 - 1e-7)))
  if metric == "auc":
    return -float(roc_auc_score(y_true, y_pred))
  raise ValueError(f"Unsupported metric: {metric}")


def caruana_greedy(P: np.ndarray, y_true: np.ndarray, metric: str, n_steps: int = 120) -> np.ndarray:
  """Caruana et al. forward greedy ensemble selection with replacement."""
  n_models = P.shape[1]
  best_i = int(np.argmin([eval_metric(y_true, P[:, i], metric) for i in range(n_models)]))
  counts = np.zeros(n_models, dtype=float)
  counts[best_i] = 1.0
  running = P[:, best_i].copy()
  best_counts = counts.copy()
  best_loss = eval_metric(y_true, running, metric)

  for step in range(2, n_steps + 1):
    losses = [eval_metric(y_true, (running + P[:, i]) / step, metric) for i in range(n_models)]
    chosen = int(np.argmin(losses))
    counts[chosen] += 1.0
    running = running + P[:, chosen]
    if losses[chosen] < best_loss:
      best_loss = losses[chosen]
      best_counts = counts.copy()

  return best_counts / best_counts.sum()


def slsqp_simplex(P: np.ndarray, y_true: np.ndarray, metric: str) -> np.ndarray:
  """Simplex-constrained convex optimization minimizing OOF loss."""
  n_models = P.shape[1]
  w0 = np.ones(n_models) / n_models
  res = minimize(
      lambda w: eval_metric(y_true, P @ w, metric),
      w0,
      method="SLSQP",
      bounds=[(0.0, 1.0)] * n_models,
      constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
      options={"ftol": 1e-10, "maxiter": 500},
  )
  w = np.clip(res.x, 0.0, 1.0)
  return w / w.sum()


def nested_cv_blend(P: np.ndarray, y_true: np.ndarray, folds: np.ndarray, metric: str, method: str = "slsqp"):
  """Evaluate ensemble method strictly out-of-fold via nested CV."""
  nested_oof = np.zeros_like(y_true, dtype=float)
  for f in np.unique(folds):
    tr, va = folds != f, folds == f
    w_f = caruana_greedy(P[tr], y_true[tr], metric) if method == "caruana" else slsqp_simplex(P[tr], y_true[tr], metric)
    nested_oof[va] = P[va] @ w_f
  full_w = caruana_greedy(P, y_true, metric) if method == "caruana" else slsqp_simplex(P, y_true, metric)
  score = eval_metric(y_true, nested_oof, metric)
  return full_w, nested_oof, (-score if metric == "auc" else score)


def main():
  parser = argparse.ArgumentParser(description="Run nested-CV Caruana & SLSQP hill-climbing ensembles on OOF .npy files.")
  parser.add_argument("--oof-dir", required=True, help="Directory with oof_*.npy files")
  parser.add_argument("--y-true", required=True, help="Path to y_true.npy")
  parser.add_argument("--folds", required=True, help="Path to cv_folds.npy")
  parser.add_argument("--metric", default="rmse", choices=["rmse", "mae", "logloss", "auc"])
  parser.add_argument("--exclude", nargs="*", default=["oof_baseline.npy"], help="OOF filenames to exclude")
  args = parser.parse_args()

  oof_dir = Path(args.oof_dir)
  y_true = np.load(args.y_true)
  folds = np.load(args.folds)

  files = sorted([p for p in oof_dir.glob("oof_*.npy") if p.name not in set(args.exclude)])
  names = [p.stem.replace("oof_", "") for p in files]
  P = np.column_stack([np.load(p) for p in files])

  w_car, _, sc_car = nested_cv_blend(P, y_true, folds, args.metric, method="caruana")
  w_slsqp, _, sc_slsqp = nested_cv_blend(P, y_true, folds, args.metric, method="slsqp")

  result = {
      "metric": args.metric,
      "n_models": len(names),
      "caruana_nested_cv": sc_car,
      "caruana_weights": {n: round(float(w), 4) for n, w in zip(names, w_car) if w >= 0.005},
      "slsqp_nested_cv": sc_slsqp,
      "slsqp_weights": {n: round(float(w), 4) for n, w in zip(names, w_slsqp) if w >= 0.005},
  }
  print(json.dumps(result, indent=2))


if __name__ == "__main__":
  main()
