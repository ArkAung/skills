#!/usr/bin/env python3
"""ELO-Style Model Duel Arena (Bradley-Terry MLE + Bootstrap 95% CI).

Runs a full round-robin tournament of head-to-head metric-exact duels across all
candidate ML models, feature variants, novel hybrids, stackers, and ensembles on
locked Out-Of-Fold (OOF) predictions, producing:
  - Order-invariant Bradley-Terry ELO ratings (centered at 1500)
  - 95% bootstrap ELO confidence intervals
  - Full pairwise head-to-head win probability matrix
  - Overall win rate, CV metric, and Arena Tier assignments
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import log_loss, mean_absolute_error, roc_auc_score, root_mean_squared_error


def metric_loss(y_true: np.ndarray, y_pred: np.ndarray, metric: str = "rmse") -> float:
  """Return scalar loss (always lower is better)."""
  if metric == "rmse":
    return float(root_mean_squared_error(y_true, y_pred))
  if metric == "mae":
    return float(mean_absolute_error(y_true, y_pred))
  if metric == "logloss":
    return float(log_loss(y_true, np.clip(y_pred, 1e-7, 1.0 - 1e-7)))
  if metric == "auc":
    return -float(roc_auc_score(y_true, y_pred))
  raise ValueError(f"Unsupported metric: {metric}")


def fit_bradley_terry_elo(win_counts: np.ndarray, total_counts: np.ndarray, reg: float = 1e-3) -> np.ndarray:
  """Fit order-invariant Bradley-Terry Elo ratings centered at 1500 (vectorized + exact grad)."""
  n = win_counts.shape[0]
  scale = np.log(10.0) / 400.0
  iu, ju = np.triu_indices(n, k=1)
  m_ij = total_counts[iu, ju]
  mask = m_ij > 0
  iu, ju, m_ij = iu[mask], ju[mask], m_ij[mask]
  w_ij = win_counts[iu, ju]
  w_ji = m_ij - w_ij

  def nll_and_grad(ratings):
    d = (ratings[iu] - ratings[ju]) * scale
    # Stable sigmoid p_ij = 1 / (1 + exp(-d))
    p_ij = 1.0 / (1.0 + np.exp(-np.clip(d, -30.0, 30.0)))
    nll = float(np.sum(w_ij * np.logaddexp(0.0, -d) + w_ji * np.logaddexp(0.0, d)))
    nll += reg * float(np.sum((ratings / 400.0) ** 2))

    # Exact gradient: d(nll)/d(d_ij) = m_ij * p_ij - w_ij
    g_edge = (m_ij * p_ij - w_ij) * scale
    grad = np.zeros(n, dtype=float)
    np.add.at(grad, iu, g_edge)
    np.add.at(grad, ju, -g_edge)
    grad += 2.0 * reg * ratings / (400.0 ** 2)
    return nll, grad

  res = minimize(nll_and_grad, np.zeros(n), jac=True, method="BFGS", options={"maxiter": 300})
  r = res.x - np.mean(res.x) + 1500.0
  return r


def run_elo_arena(
    oof_dict: dict[str, np.ndarray],
    y_true: np.ndarray,
    metric: str = "rmse",
    n_duels: int = 200,
    match_frac: float = 0.5,
    n_bootstrap_ci: int = 60,
    seed: int = 42,
):
  """Run round-robin head-to-head duels and compute ELO leaderboard + win matrix."""
  rng = np.random.default_rng(seed)
  names = list(oof_dict.keys())
  n_models = len(names)
  n_samples = len(y_true)
  match_size = max(50, int(n_samples * match_frac))

  # Pre-evaluate every model on every match slice (fast O(n_models * n_duels))
  match_losses = np.zeros((n_duels, n_models), dtype=float)
  for d in range(n_duels):
    idx = rng.choice(n_samples, size=match_size, replace=True)
    yt_m = y_true[idx]
    for m_idx, name in enumerate(names):
      match_losses[d, m_idx] = metric_loss(yt_m, oof_dict[name][idx], metric=metric)

  # Pairwise win counts across the n_duels matches
  tol = 1e-8
  win_counts = np.zeros((n_models, n_models), dtype=float)
  total_counts = np.full((n_models, n_models), float(n_duels))
  np.fill_diagonal(total_counts, 0.0)

  for i in range(n_models):
    for j in range(i + 1, n_models):
      diff = match_losses[:, j] - match_losses[:, i]  # positive => i has lower loss (i wins)
      w_i = float(np.sum(diff > tol) + 0.5 * np.sum(np.abs(diff) <= tol))
      win_counts[i, j] = w_i
      win_counts[j, i] = n_duels - w_i

  win_prob = np.divide(win_counts, np.maximum(total_counts, 1.0))
  np.fill_diagonal(win_prob, 0.5)

  elo_point = fit_bradley_terry_elo(win_counts, total_counts)

  # Bootstrap 95% CI over match indices
  boot_elos = np.zeros((n_bootstrap_ci, n_models), dtype=float)
  for b in range(n_bootstrap_ci):
    b_idx = rng.integers(0, n_duels, size=n_duels)
    ml_b = match_losses[b_idx]
    wc_b = np.zeros((n_models, n_models), dtype=float)
    for i in range(n_models):
      for j in range(i + 1, n_models):
        diff = ml_b[:, j] - ml_b[:, i]
        w_i = float(np.sum(diff > tol) + 0.5 * np.sum(np.abs(diff) <= tol))
        wc_b[i, j] = w_i
        wc_b[j, i] = n_duels - w_i
    boot_elos[b] = fit_bradley_terry_elo(wc_b, total_counts)

  elo_lo = np.percentile(boot_elos, 2.5, axis=0)
  elo_hi = np.percentile(boot_elos, 97.5, axis=0)

  rows = []
  for i, name in enumerate(names):
    cv_val = metric_loss(y_true, oof_dict[name], metric=metric)
    if metric == "auc":
      cv_val = -cv_val
    avg_win_rate = float(np.sum(win_counts[i]) / np.sum(total_counts[i]) * 100.0)
    undefeated_vs = int(np.sum(win_prob[i] > 0.5))
    rows.append({
        "model": name,
        "elo": float(elo_point[i]),
        "elo_ci_lo": float(elo_lo[i]),
        "elo_ci_hi": float(elo_hi[i]),
        "win_rate_pct": avg_win_rate,
        "opponents_beaten": undefeated_vs,
        "total_opponents": n_models - 1,
        "oof_metric": cv_val,
    })

  lb_df = pd.DataFrame(rows).sort_values("elo", ascending=False).reset_index(drop=True)
  lb_df["rank"] = np.arange(1, len(lb_df) + 1)

  # Assign Arena Tiers by rank & Elo
  tiers = []
  for _, r in lb_df.iterrows():
    if r["rank"] == 1:
      tiers.append("S+ Grand Champion")
    elif r["elo"] >= lb_df["elo"].max() - 45:
      tiers.append("S Finalist")
    elif r["elo"] >= 1520:
      tiers.append("A Contender")
    elif r["elo"] >= 1450:
      tiers.append("B Challenger")
    else:
      tiers.append("C Baseline")
  lb_df["tier"] = tiers

  ordered_names = list(lb_df["model"])
  win_df = pd.DataFrame(win_prob, index=names, columns=names).loc[ordered_names, ordered_names]
  return lb_df, win_df


def main():
  parser = argparse.ArgumentParser(description="Run ELO Model Duel Arena on cached OOF .npy predictions.")
  parser.add_argument("--oof-dir", required=True, help="Directory with oof_*.npy files")
  parser.add_argument("--y-true", required=True, help="Path to y_true.npy")
  parser.add_argument("--metric", default="rmse", choices=["rmse", "mae", "logloss", "auc"])
  parser.add_argument("--n-duels", type=int, default=200)
  parser.add_argument("--out-leaderboard", default="/content/elo_arena_leaderboard.csv")
  parser.add_argument("--out-matrix", default="/content/elo_arena_win_matrix.csv")
  args = parser.parse_args()

  oof_dir = Path(args.oof_dir)
  y_true = np.load(args.y_true)
  oof_dict = {
      p.stem.replace("oof_", ""): np.load(p)
      for p in sorted(oof_dir.glob("oof_*.npy"))
  }
  lb_df, win_df = run_elo_arena(oof_dict, y_true, metric=args.metric, n_duels=args.n_duels)
  lb_df.to_csv(args.out_leaderboard, index=False)
  win_df.to_csv(args.out_matrix)
  print(lb_df[["rank", "model", "elo", "win_rate_pct", "opponents_beaten", "oof_metric", "tier"]].to_string(index=False))


if __name__ == "__main__":
  main()
