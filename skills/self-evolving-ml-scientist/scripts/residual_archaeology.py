#!/usr/bin/env python3
"""Residual Archaeology & Adversarial Shift Scanner.

Inspects the current champion's out-of-fold residuals to automatically discover:
  1. Adversarial Validation train-vs-test ROC-AUC and top shifting features.
  2. Shallow residual-tree error pockets (which exact feature slices carry the
     highest absolute error and squared error share).
  3. Group-level residual hot spots across categorical regimes.
  4. Quantitative Paradigm Spawn Proposals for the next evolutionary round.
"""

import argparse
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeRegressor, export_text


def adversarial_validation_scan(X_tr: pd.DataFrame, X_te: pd.DataFrame, seed: int = 42) -> dict:
  """Measure train-vs-test distinguishability and density-ratio weights."""
  shared = [c for c in X_tr.columns if c in X_te.columns]
  X_all = pd.concat([X_tr[shared], X_te[shared]], ignore_index=True).copy()
  y_adv = np.array([0] * len(X_tr) + [1] * len(X_te))
  for c in X_all.columns:
    if X_all[c].dtype == "object":
      X_all[c] = X_all[c].astype("category")

  skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
  oof_p = np.zeros(len(X_all))
  imp = np.zeros(len(shared))
  for ti, vi in skf.split(X_all, y_adv):
    m = lgb.LGBMClassifier(
        n_estimators=180, learning_rate=0.03, num_leaves=15,
        subsample=0.8, colsample_bytree=0.7, random_state=seed, verbosity=-1,
    )
    m.fit(X_all.iloc[ti], y_adv[ti])
    oof_p[vi] = m.predict_proba(X_all.iloc[vi])[:, 1]
    imp += m.feature_importances_ / 5.0

  auc = float(roc_auc_score(y_adv, oof_p))
  p_tr = np.clip(oof_p[:len(X_tr)], 0.05, 0.95)
  density_weights = (p_tr / (1.0 - p_tr))
  density_weights = density_weights / np.mean(density_weights)

  top_shift = pd.Series(imp, index=shared).sort_values(ascending=False).head(8)
  return {
      "adversarial_auc": round(auc, 4),
      "shift_severity": "low (nearly i.i.d.)" if auc < 0.55 else ("moderate" if auc < 0.70 else "high"),
      "top_shift_features": {k: round(float(v), 1) for k, v in top_shift.items()},
      "train_density_weights": density_weights,
  }


def mine_residual_pockets(
    X_tr: pd.DataFrame,
    y_true: np.ndarray,
    y_oof: np.ndarray,
    cat_cols: list[str] | None = None,
    top_k_rows: int = 15,
) -> dict:
  """Mine systematic blind spots in the champion's OOF residuals."""
  resid = y_true - y_oof
  abs_err = np.abs(resid)
  sq_err = resid ** 2
  total_sq = float(np.sum(sq_err))
  overall_rmse = float(np.sqrt(np.mean(sq_err)))

  # 1. Concentration: what % of total squared error comes from worst 1%, 2%, 5% of rows?
  order = np.argsort(sq_err)[::-1]
  n = len(y_true)
  conc = {}
  for pct in (1, 2, 5, 10):
    k = max(1, int(round(n * pct / 100.0)))
    conc[f"top_{pct}pct_rows_sq_err_share"] = round(100.0 * float(np.sum(sq_err[order[:k]])) / max(total_sq, 1e-12), 2)

  # 2. Fit a shallow numeric residual tree to expose interpretable failure rules
  num_df = X_tr.select_dtypes(include=[np.number]).copy()
  num_df = num_df.fillna(num_df.median())
  tree_rules = ""
  if num_df.shape[1] > 0:
    dt = DecisionTreeRegressor(max_depth=3, min_samples_leaf=max(12, n // 60), random_state=42)
    dt.fit(num_df, abs_err)
    tree_rules = export_text(dt, feature_names=list(num_df.columns), decimals=2)

  # 3. Categorical regime hot spots (groups with >= 8 rows & RMSE > 1.2x overall)
  if cat_cols is None:
    cat_cols = [c for c in X_tr.columns if not pd.api.types.is_numeric_dtype(X_tr[c])]
  hotspots = []
  for c in cat_cols:
    s = X_tr[c].fillna("NA").astype(str)
    for val, idxs in s.groupby(s).groups.items():
      if len(idxs) < 8:
        continue
      g_rmse = float(np.sqrt(np.mean(sq_err[idxs])))
      if g_rmse > 1.25 * overall_rmse:
        hotspots.append({
            "column": c,
            "value": str(val),
            "count": int(len(idxs)),
            "group_rmse": round(g_rmse, 5),
            "ratio_vs_overall": round(g_rmse / max(overall_rmse, 1e-12), 2),
            "mean_bias": round(float(np.mean(resid[idxs])), 5),
            "sq_err_share_pct": round(100.0 * float(np.sum(sq_err[idxs])) / max(total_sq, 1e-12), 2),
        })
  hotspots = sorted(hotspots, key=lambda d: -d["sq_err_share_pct"])[:12]

  # 4. Target decile error profile
  deciles = pd.qcut(y_true, q=10, labels=[f"D{i}" for i in range(1, 11)], duplicates="drop")
  decile_rmse = {}
  for d_lbl, idxs in pd.Series(deciles).groupby(deciles, observed=False).groups.items():
    decile_rmse[str(d_lbl)] = {
        "rmse": round(float(np.sqrt(np.mean(sq_err[idxs]))), 5),
        "bias": round(float(np.mean(resid[idxs])), 5),
    }

  # 5. Automated Paradigm Spawn Proposals based on discovered geometry
  proposals = []
  if conc["top_1pct_rows_sq_err_share"] > 18.0:
    proposals.append(
        "HEAVY TAIL CONCENTRATION: Top 1% rows drive >18% of MSE. Spawn Huber/PseudoHuber/Tukey-Trimean Quantile "
        "models + soft leverage downweighting + keep all rows in tree paradigms."
    )
  if any(h["ratio_vs_overall"] > 1.5 for h in hotspots):
    top_h = hotspots[0]
    proposals.append(
        f"REGIME BIAS HOTSPOT: {top_h['column']}={top_h['value']} has {top_h['ratio_vs_overall']}x RMSE "
        f"(bias={top_h['mean_bias']:+.4f}, {top_h['sq_err_share_pct']}% of total MSE). Spawn targeted interactions "
        f"with {top_h['column']} and native-CTR CatBoost (max_ctr_complexity=2)."
    )
  d_vals = [v["rmse"] for v in decile_rmse.values()]
  if len(d_vals) >= 4 and max(d_vals[0], d_vals[-1]) > 1.35 * float(np.median(d_vals)):
    proposals.append(
        "TAIL DECILE ERROR SPIKE: Extreme low/high target deciles have >1.35x median RMSE. Spawn multiplicative "
        "ratio-target decomposition (log(y / size_driver)) + Regime-Gated Dual GA blending."
    )

  return {
      "overall_rmse": round(overall_rmse, 5),
      "error_concentration": conc,
      "top_categorical_hotspots": hotspots,
      "decile_profile": decile_rmse,
      "residual_tree_rules": tree_rules,
      "worst_row_indices": [int(i) for i in order[:top_k_rows]],
      "paradigm_proposals": proposals,
  }


def main():
  parser = argparse.ArgumentParser(description="Run Residual Archaeology + Adversarial Validation.")
  parser.add_argument("--train-csv", required=True)
  parser.add_argument("--test-csv", required=True)
  parser.add_argument("--y-true", required=True)
  parser.add_argument("--y-oof", required=True)
  parser.add_argument("--drop-cols", nargs="*", default=["Id", "SalePrice"])
  args = parser.parse_args()

  X_tr = pd.read_csv(args.train_csv).drop(columns=[c for c in args.drop_cols if c in pd.read_csv(args.train_csv, nrows=1).columns])
  X_te = pd.read_csv(args.test_csv).drop(columns=[c for c in args.drop_cols if c in pd.read_csv(args.test_csv, nrows=1).columns])
  y_true = np.load(args.y_true)
  y_oof = np.load(args.y_oof)

  adv = adversarial_validation_scan(X_tr, X_te)
  adv_print = {k: v for k, v in adv.items() if k != "train_density_weights"}
  arch = mine_residual_pockets(X_tr, y_true, y_oof)
  print(json.dumps({"adversarial_scan": adv_print, "residual_archaeology": arch}, indent=2))


if __name__ == "__main__":
  main()
