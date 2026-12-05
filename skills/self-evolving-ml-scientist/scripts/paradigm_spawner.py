#!/usr/bin/env python3
"""Reusable 4-Axis Paradigm Spawner utilities for Self-Evolving Tabular ML.

Provides general-purpose, leak-free building blocks across orthogonal modeling axes:
  - compute_cauchy_irls_weights: Soft Cauchy leverage weighting inside each fold so
    linear/kernel/spline models resist extreme non-market outliers without deleting rows.
  - TargetRatioDecomposer: Multiplicative target decomposition log(y / size_driver)
    to reduce target variance and cure tree upper/lower scale-extrapolation caps.
  - compute_group_relative_features: Strictly X-only (train-fold stats) relative ratios
    and differences within grouping categories (e.g., Neighborhood).
  - inner_oof_multi_target_encode: Leak-free inner-KFold smoothed OOF means + spread
    stats across multiple target views (e.g., y_log and y_ppsf).
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold


def compute_cauchy_irls_weights(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    alpha: float = 20.0,
    scale: float | None = 0.22,
    min_weight: float = 0.05,
    n_iters: int = 2,
) -> np.ndarray:
  """Compute smooth Cauchy IRLS leverage weights strictly from in-fold (X_tr, y_tr).

  Extreme non-market anomalies receive weight near min_weight instead of hard deletion,
  preserving stable slopes across the full official training fold. When scale is None,
  adapts automatically to 2.5 * robust MAD of initial residuals.
  """
  weights = np.ones(len(y_tr), dtype=float)
  eff_scale = scale
  for _ in range(max(1, n_iters)):
    reg = Ridge(alpha=alpha)
    reg.fit(X_tr, y_tr, sample_weight=weights)
    resid = y_tr - reg.predict(X_tr)
    if eff_scale is None:
      mad = float(np.median(np.abs(resid - np.median(resid))))
      eff_scale = max(2.5 * 1.4826 * mad, 1e-4)
    weights = np.clip(1.0 / (1.0 + (resid / max(float(eff_scale), 1e-6)) ** 2), min_weight, 1.0)
  return weights


class TargetRatioDecomposer:
  """Multiplicative target decomposition: y_ratio = log(y_raw / size_driver)."""

  def __init__(self, min_driver: float = 100.0):
    self.min_driver = float(min_driver)

  def _safe_driver(self, size_driver: np.ndarray) -> np.ndarray:
    return np.maximum(np.asarray(size_driver, dtype=float), self.min_driver)

  def transform(self, y_log: np.ndarray, size_driver: np.ndarray) -> np.ndarray:
    """Convert log1p(y_raw) target into log(y_raw / safe_driver)."""
    y_raw = np.maximum(np.expm1(np.asarray(y_log, dtype=float)), 1.0)
    drv = self._safe_driver(size_driver)
    return np.log(y_raw / drv)

  def inverse_transform(self, pred_ratio: np.ndarray, size_driver: np.ndarray) -> np.ndarray:
    """Reconstruct exact log1p(y_raw) scale predictions from predicted log(y_raw / drv)."""
    drv = self._safe_driver(size_driver)
    y_raw_pred = drv * np.exp(np.clip(np.asarray(pred_ratio, dtype=float), -10.0, 12.0))
    return np.log1p(np.maximum(y_raw_pred, 0.0))


def compute_group_relative_features(
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    te_df: pd.DataFrame,
    group_col: str,
    num_cols: list[str],
    eps: float = 1.0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
  """Add strictly X-only group-relative ratio and difference features from tr_df stats."""
  tr, va, te = tr_df.copy(), va_df.copy(), te_df.copy()
  if group_col not in tr.columns:
    return tr, va, te

  g_keys_tr = tr[group_col].astype(str)
  g_keys_va = va[group_col].astype(str)
  g_keys_te = te[group_col].astype(str)

  for col in num_cols:
    if col not in tr.columns:
      continue
    vals_tr = pd.to_numeric(tr[col], errors="coerce")
    glob_med = float(vals_tr.median()) if np.isfinite(vals_tr.median()) else 0.0
    glob_mean = float(vals_tr.mean()) if np.isfinite(vals_tr.mean()) else 0.0
    med_map = vals_tr.groupby(g_keys_tr).median()
    mean_map = vals_tr.groupby(g_keys_tr).mean()

    for df_i, gk in ((tr, g_keys_tr), (va, g_keys_va), (te, g_keys_te)):
      v = pd.to_numeric(df_i[col], errors="coerce").fillna(glob_med)
      m_med = gk.map(med_map).fillna(glob_med).values
      m_mean = gk.map(mean_map).fillna(glob_mean).values
      denom = np.where(np.abs(m_med) > eps, m_med, np.sign(m_med) * eps + eps)
      df_i[f"{col}_rel_{group_col}_ratio"] = v.values / np.maximum(np.abs(denom), eps)
      df_i[f"{col}_rel_{group_col}_diff"] = v.values - m_mean

  return tr, va, te


def inner_oof_multi_target_encode(
    tr_df: pd.DataFrame,
    y_tr_dict: dict[str, np.ndarray],
    va_df: pd.DataFrame,
    te_df: pd.DataFrame,
    cat_cols: list[str],
    smoothing: float = 10.0,
    n_splits: int = 5,
    seed: int = 42,
    include_iqr: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
  """Leak-free inner-KFold smoothed OOF means (+ optional spread) across multiple targets."""
  tr, va, te = tr_df.copy(), va_df.copy(), te_df.copy()
  kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
  splits = list(kf.split(tr))

  for t_name, y_vec in y_tr_dict.items():
    y_arr = np.asarray(y_vec, dtype=float)
    g_mean = float(np.mean(y_arr))
    g_iqr = float(np.percentile(y_arr, 75) - np.percentile(y_arr, 25))

    for col in cat_cols:
      if col not in tr.columns:
        continue
      s_tr = tr[col].astype(str).values
      s_va = va[col].astype(str)
      s_te = te[col].astype(str)

      tr_mean_col = np.full(len(tr), g_mean, dtype=float)
      tr_iqr_col = np.full(len(tr), g_iqr, dtype=float) if include_iqr else None

      for itr, iva in splits:
        df_tmp = pd.DataFrame({"k": s_tr[itr], "y": y_arr[itr]})
        grp = df_tmp.groupby("k")["y"]
        cnt = grp.count()
        mn = grp.mean()
        sm_mean = (cnt * mn + smoothing * g_mean) / (cnt + smoothing)
        tr_mean_col[iva] = pd.Series(s_tr[iva]).map(sm_mean).fillna(g_mean).values

        if include_iqr:
          q75 = grp.quantile(0.75)
          q25 = grp.quantile(0.25)
          iqr_v = q75 - q25
          sm_iqr = (cnt * iqr_v + smoothing * g_iqr) / (cnt + smoothing)
          tr_iqr_col[iva] = pd.Series(s_tr[iva]).map(sm_iqr).fillna(g_iqr).values

      df_full = pd.DataFrame({"k": s_tr, "y": y_arr})
      grp_f = df_full.groupby("k")["y"]
      cnt_f = grp_f.count()
      mn_f = grp_f.mean()
      sm_full = (cnt_f * mn_f + smoothing * g_mean) / (cnt_f + smoothing)

      tr[f"{col}_TE_{t_name}_mean"] = tr_mean_col
      va[f"{col}_TE_{t_name}_mean"] = s_va.map(sm_full).fillna(g_mean).values
      te[f"{col}_TE_{t_name}_mean"] = s_te.map(sm_full).fillna(g_mean).values

      if include_iqr:
        q75_f = grp_f.quantile(0.75)
        q25_f = grp_f.quantile(0.25)
        sm_iqr_f = (cnt_f * (q75_f - q25_f) + smoothing * g_iqr) / (cnt_f + smoothing)
        tr[f"{col}_TE_{t_name}_iqr"] = tr_iqr_col
        va[f"{col}_TE_{t_name}_iqr"] = s_va.map(sm_iqr_f).fillna(g_iqr).values
        te[f"{col}_TE_{t_name}_iqr"] = s_te.map(sm_iqr_f).fillna(g_iqr).values

  return tr, va, te


def soft_tail_guard(
    pred_unbounded: np.ndarray,
    pred_anchor: np.ndarray,
    max_dev: float = 0.25,
) -> np.ndarray:
  """Smoothly bound extreme linear/neural tail extrapolations around a bounded tree anchor."""
  anchor = np.asarray(pred_anchor, dtype=float)
  diff = np.asarray(pred_unbounded, dtype=float) - anchor
  scale = max(float(max_dev), 1e-6)
  return anchor + scale * np.tanh(diff / scale)


def tune_soft_tail_guard_oof(
    raw_oof: np.ndarray,
    raw_test: np.ndarray,
    anchor_oof: np.ndarray,
    anchor_test: np.ndarray,
    y_true: np.ndarray,
    folds: np.ndarray,
    grid: tuple[float, ...] = (0.12, 0.16, 0.20, 0.24, 0.30),
) -> tuple[np.ndarray, np.ndarray, list[float]]:
  """Select tanh tail-guard max_dev strictly inside each outer training fold."""
  uniq = np.unique(folds)
  g_oof = np.zeros_like(raw_oof, dtype=float)
  g_te = np.zeros_like(raw_test, dtype=float)
  chosen = []
  for f in uniq:
    tr, va = folds != f, folds == f
    best_d, best_rmse = float(grid[0]), float("inf")
    for d in grid:
      cand = soft_tail_guard(raw_oof[tr], anchor_oof[tr], max_dev=float(d))
      sc = float(np.sqrt(np.mean((y_true[tr] - cand) ** 2)))
      if sc < best_rmse:
        best_rmse, best_d = sc, float(d)
    chosen.append(best_d)
    g_oof[va] = soft_tail_guard(raw_oof[va], anchor_oof[va], max_dev=best_d)
    g_te += soft_tail_guard(raw_test, anchor_test, max_dev=best_d) / len(uniq)
  return g_oof, g_te, chosen


