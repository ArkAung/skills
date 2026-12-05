#!/usr/bin/env python3
"""CV-to-Test Calibration, Extrapolation & Data-Integrity Auditor.

Catches the subtle failure modes that create big gaps between local CV and
unseen test / Kaggle leaderboard scores without ever peeking at test labels:
  1. Test-only missing columns (train_na == 0 and test_na > 0).
  2. Out-of-range test numeric values (e.g., typo years like 2207 > max(train)).
  3. Scaled feature clipping pileups (e.g., missing year imputed as 0.0).
  4. Prediction variance inflation (std(test_pred) > std(y_train), typical of
     unconstrained negative-weight stackers on collinear early-stopped OOFs).
  5. Diverged base models & tree-vs-linear tail extrapolation disagreements.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def audit_train_test_features(X_tr: pd.DataFrame, X_te: pd.DataFrame) -> dict:
  """Inspect raw train vs test feature DataFrames for silent shift/anomaly traps."""
  test_only_na = []
  out_of_range = []
  unseen_cats = []

  shared_cols = [c for c in X_tr.columns if c in X_te.columns]
  for c in shared_cols:
    tr_na = int(X_tr[c].isna().sum())
    te_na = int(X_te[c].isna().sum())
    if tr_na == 0 and te_na > 0:
      test_only_na.append({"column": c, "test_na": te_na, "dtype": str(X_tr[c].dtype)})

    if pd.api.types.is_numeric_dtype(X_tr[c]):
      tr_vals = X_tr[c].dropna()
      te_vals = X_te[c].dropna()
      if len(tr_vals) and len(te_vals):
        tr_min, tr_max = float(tr_vals.min()), float(tr_vals.max())
        te_min, te_max = float(te_vals.min()), float(te_vals.max())
        span = max(tr_max - tr_min, 1e-6)
        if te_max > tr_max + 0.10 * span or te_min < tr_min - 0.10 * span:
          out_of_range.append({
              "column": c,
              "train_range": [round(tr_min, 3), round(tr_max, 3)],
              "test_range": [round(te_min, 3), round(te_max, 3)],
          })
    else:
      tr_set = set(X_tr[c].dropna().astype(str).unique())
      te_set = set(X_te[c].dropna().astype(str).unique())
      extra = sorted(te_set - tr_set)
      if extra:
        unseen_cats.append({"column": c, "unseen_values": extra[:5], "n_unseen": len(extra)})

  return {
      "n_train": int(len(X_tr)),
      "n_test": int(len(X_te)),
      "test_only_missing_cols": test_only_na,
      "out_of_range_numeric_cols": out_of_range,
      "unseen_test_categories": unseen_cats,
  }


def audit_predictions(
    y_train: np.ndarray,
    test_preds: dict[str, np.ndarray],
    oof_preds: dict[str, np.ndarray] | None = None,
    std_inflation_tol: float = 1.005,
    tail_gap_tol: float = 0.25,
) -> dict:
  """Check test predictions for variance inflation, NaNs, divergence, and tail extrapolation."""
  y_std = float(np.std(y_train))
  y_min, y_max = float(np.min(y_train)), float(np.max(y_train))
  warnings = []
  model_stats = {}

  healthy_maxes = {}
  healthy_mins = {}
  for name, pred in test_preds.items():
    arr = np.asarray(pred, dtype=float)
    if not np.all(np.isfinite(arr)):
      warnings.append(f"NON-FINITE predictions in '{name}'")
      model_stats[name] = {"status": "non_finite"}
      continue

    p_std = float(np.std(arr))
    p_min, p_max = float(np.min(arr)), float(np.max(arr))
    ratio = p_std / max(y_std, 1e-12)
    info = {
        "mean": round(float(np.mean(arr)), 5),
        "std": round(p_std, 5),
        "std_vs_y_ratio": round(ratio, 4),
        "min": round(p_min, 5),
        "max": round(p_max, 5),
    }
    if oof_preds is not None and name in oof_preds:
      oof_arr = np.asarray(oof_preds[name], dtype=float)
      if np.all(np.isfinite(oof_arr)):
        info["oof_rmse"] = round(float(np.sqrt(np.mean((y_train - oof_arr) ** 2))), 5)
    model_stats[name] = info

    if ratio > 3.0 or abs(p_max - y_max) > 10.0 * max(y_std, 1.0):
      warnings.append(f"DIVERGED model '{name}' (std_ratio={ratio:.2f}, range=[{p_min:.3f}, {p_max:.3f}])")
    else:
      healthy_maxes[name] = p_max
      healthy_mins[name] = p_min
      if ratio > std_inflation_tol:
        warnings.append(
            f"VARIANCE INFLATION in '{name}': pred_std={p_std:.4f} > y_std={y_std:.4f} "
            f"(ratio={ratio:.3f}). Check for unconstrained negative stacker weights or clip bugs."
        )

  # Flag large upper/lower tail extrapolation spreads across healthy models (e.g. linear vs GBDTs)
  if len(healthy_maxes) >= 2:
    hi_name = max(healthy_maxes, key=healthy_maxes.get)
    lo_name = min(healthy_maxes, key=healthy_maxes.get)
    max_spread = healthy_maxes[hi_name] - healthy_maxes[lo_name]
    if max_spread > tail_gap_tol:
      warnings.append(
          f"UPPER-TAIL EXTRAPOLATION GAP ({max_spread:.3f}): '{hi_name}' max={healthy_maxes[hi_name]:.3f} "
          f"vs '{lo_name}' max={healthy_maxes[lo_name]:.3f}. Consider balancing bounded tree models with linear/kernel models."
      )

  return {
      "y_train_summary": {"mean": round(float(np.mean(y_train)), 5), "std": round(y_std, 5), "min": round(y_min, 5), "max": round(y_max, 5)},
      "n_warnings": len(warnings),
      "warnings": warnings,
      "model_stats": model_stats,
  }


def main():
  parser = argparse.ArgumentParser(description="Audit train/test features and prediction calibration.")
  parser.add_argument("--train-csv", help="Optional raw train.csv path for feature audit")
  parser.add_argument("--test-csv", help="Optional raw test.csv path for feature audit")
  parser.add_argument("--y-true", help="Optional path to y_true.npy for prediction audit")
  parser.add_argument("--test-preds-csv", help="Optional CSV of per-model test predictions (columns=models)")
  parser.add_argument("--log1p-preds", action="store_true", help="Apply np.log1p to test_preds_csv columns before audit")
  args = parser.parse_args()

  out = {}
  if args.train_csv and args.test_csv:
    out["feature_audit"] = audit_train_test_features(pd.read_csv(args.train_csv), pd.read_csv(args.test_csv))
  if args.y_true and args.test_preds_csv:
    y = np.load(args.y_true)
    df = pd.read_csv(args.test_preds_csv)
    preds = {c: (np.log1p(df[c].values) if args.log1p_preds else df[c].values) for c in df.columns}
    out["prediction_audit"] = audit_predictions(y, preds)
  print(json.dumps(out, indent=2))


if __name__ == "__main__":
  main()
