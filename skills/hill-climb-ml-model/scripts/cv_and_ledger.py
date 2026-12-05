#!/usr/bin/env python3
"""Reusable locked-CV fold splitter and KEEP/REVERT experiment ledger for hill-climb-ml-model."""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold


def create_locked_folds(
    y: np.ndarray,
    task: str = "regression",
    n_splits: int = 5,
    seed: int = 42,
    groups: np.ndarray | None = None,
    save_path: str | Path | None = "/content/cv_folds.npy",
) -> np.ndarray:
  """Create reproducible fold indices (0..n_splits-1) matching data structure."""
  n = len(y)
  folds = np.zeros(n, dtype=int)
  if groups is not None:
    splitter = GroupKFold(n_splits=n_splits)
    splits = splitter.split(np.zeros(n), y, groups)
  elif task == "classification":
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = splitter.split(np.zeros(n), y)
  else:
    # Stratified decile binning for regression stabilizes fold variance
    n_bins = min(10, max(2, n // (n_splits * 10)))
    bins = pd.qcut(y, q=n_bins, labels=False, duplicates="drop")
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = splitter.split(np.zeros(n), bins)

  for f, (_, va_idx) in enumerate(splits):
    folds[va_idx] = f

  if save_path is not None:
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    np.save(save_path, folds)
  return folds


class ExperimentLedger:
  """Tracks hill-climbing iterations with a dual-criterion KEEP/REVERT gate."""

  def __init__(
      self,
      folds: np.ndarray,
      lower_is_better: bool = True,
      log_path: str | Path = "/content/hill_climb_log.csv",
      min_delta: float = 1e-5,
      strong_delta: float = 5e-4,
  ):
    self.folds = folds
    self.n_splits = int(len(np.unique(folds)))
    self.lower_is_better = lower_is_better
    self.log_path = Path(log_path)
    self.min_delta = min_delta
    self.strong_delta = strong_delta
    self.rows = []
    self.best_score = float("inf") if lower_is_better else -float("inf")
    self.best_std = float("inf")
    self.best_fold_scores = np.full(self.n_splits, self.best_score)
    self.best_oof = None

  def _is_better(self, a: float, b: float, margin: float = 0.0) -> bool:
    return (a < b - margin) if self.lower_is_better else (a > b + margin)

  def record(
      self,
      iter_id: int,
      phase: str,
      short_name: str,
      hypothesis: str,
      oof_pred: np.ndarray,
      y_true: np.ndarray,
      metric_fn,
      train_time_s: float,
      backend: str = "CPU",
      extra: dict | None = None,
  ) -> bool:
    overall = float(metric_fn(y_true, oof_pred))
    f_scores = np.array([float(metric_fn(y_true[self.folds == f], oof_pred[self.folds == f])) for f in range(self.n_splits)])
    cv_std = float(np.std(f_scores))

    is_first = len(self.rows) == 0
    folds_won = (
        self.n_splits
        if is_first
        else int(np.sum([self._is_better(f_scores[f], self.best_fold_scores[f]) for f in range(self.n_splits)]))
    )
    delta = 0.0 if is_first else (overall - self.best_score)

    consistent = self._is_better(overall, self.best_score, self.min_delta) and folds_won >= (self.n_splits // 2 + 1)
    strong_low_var = self._is_better(overall, self.best_score, self.strong_delta) and (cv_std <= self.best_std + 5e-4)

    if is_first or consistent or strong_low_var:
      decision = "KEEP"
      self.best_score = overall
      self.best_std = cv_std
      self.best_fold_scores = f_scores
      self.best_oof = oof_pred.copy()
    else:
      decision = "REVERT"

    row = {
        "iter_id": iter_id,
        "phase": phase,
        "short_name": short_name,
        "hypothesis": hypothesis,
        "cv_score": overall,
        "cv_std": cv_std,
        "delta_vs_best": delta,
        "folds_improved": folds_won,
        "decision": decision,
        "train_time_s": round(float(train_time_s), 2),
        "backend": backend,
    }
    if extra:
      row.update(extra)
    self.rows.append(row)
    pd.DataFrame(self.rows).to_csv(self.log_path, index=False)
    return decision == "KEEP"
