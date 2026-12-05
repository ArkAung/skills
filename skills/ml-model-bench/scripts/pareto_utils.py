#!/usr/bin/env python3
"""Compute Pareto optimality, composite efficiency scores, and winners from a benchmark CSV."""

import argparse
import json

import numpy as np
import pandas as pd


def score_benchmark(
    df: pd.DataFrame,
    metric_col: str = "test_rmse",
    time_col: str = "train_time_s",
    lower_is_better: bool = True,
    acc_weight: float = 0.75,
) -> pd.DataFrame:
  """Add `is_pareto`, `efficiency_distance`, and `efficiency_score` (0-100)."""
  out = df.copy()
  # Convert primary metric to an error (lower is better) for uniform Pareto math
  err = out[metric_col].astype(float) if lower_is_better else -out[metric_col].astype(float)
  t = out[time_col].astype(float)

  pareto = []
  for i in range(len(out)):
    dominated = ((err <= err.iloc[i]) & (t <= t.iloc[i]) & ((err < err.iloc[i]) | (t < t.iloc[i]))).any()
    pareto.append(not dominated)
  out["is_pareto"] = pareto

  err_span = max(float(err.max() - err.min()), 1e-12)
  err_norm = (err - err.min()) / err_span

  log_t = np.log10(np.maximum(t, 1e-4))
  t_span = max(float(log_t.max() - log_t.min()), 1e-12)
  t_norm = (log_t - log_t.min()) / t_span

  out["efficiency_distance"] = np.sqrt(acc_weight * err_norm**2 + (1.0 - acc_weight) * t_norm**2)
  out["efficiency_score"] = 100.0 * (1.0 - out["efficiency_distance"])
  out = out.sort_values(metric_col, ascending=lower_is_better).reset_index(drop=True)
  return out


def summarize_winners(
    df: pd.DataFrame,
    metric_col: str = "test_rmse",
    lower_is_better: bool = True,
    infer_col: str = "infer_ms_per_1k",
    top_acc_quantile: float = 0.5,
) -> dict:
  best_acc = df.sort_values(metric_col, ascending=lower_is_better).iloc[0]
  best_eff = df.sort_values("efficiency_score", ascending=False).iloc[0]

  # Fastest strong inference model among the top half of accuracy models
  n_strong = max(1, int(np.ceil(len(df) * top_acc_quantile)))
  strong = df.sort_values(metric_col, ascending=lower_is_better).head(n_strong)
  best_infer = strong.sort_values(infer_col, ascending=True).iloc[0] if infer_col in df.columns else best_eff

  return {
      "best_accuracy": best_acc.to_dict(),
      "best_efficiency": best_eff.to_dict(),
      "fastest_strong_serving": best_infer.to_dict(),
      "pareto_models": df.loc[df["is_pareto"], "model"].tolist(),
  }


def main():
  parser = argparse.ArgumentParser(description="Score Pareto optimality and efficiency on benchmark results CSV.")
  parser.add_argument("--csv", required=True, help="Input benchmark CSV path")
  parser.add_argument("--out", help="Optional output CSV path (defaults to overwriting --csv)")
  parser.add_argument("--metric", default="test_rmse", help="Primary accuracy/error column")
  parser.add_argument("--time-col", default="train_time_s", help="Compute time/cost column")
  parser.add_argument("--higher-is-better", action="store_true", help="Set for AUC/F1/R2 metrics")
  parser.add_argument("--acc-weight", type=float, default=0.75, help="Accuracy weight in efficiency score")
  args = parser.parse_args()

  df = pd.read_csv(args.csv)
  scored = score_benchmark(
      df,
      metric_col=args.metric,
      time_col=args.time_col,
      lower_is_better=not args.higher_is_better,
      acc_weight=args.acc_weight,
  )
  out_path = args.out or args.csv
  scored.to_csv(out_path, index=False)
  winners = summarize_winners(scored, metric_col=args.metric, lower_is_better=not args.higher_is_better)
  print(json.dumps(winners, indent=2, default=str))


if __name__ == "__main__":
  main()
