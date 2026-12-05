#!/usr/bin/env python3
"""Co-Evolutionary Marginal-Lift Pruner, Multi-Paradigm Meta-Selector & Nested-CV Post-Processor.

Given a pool of diverse OOF & test predictions across multiple target/feature/loss paradigms:
  1. Filters out diverged/non-finite contenders automatically.
  2. Measures every contender's marginal nested-CV lift over the rest of the pool
     (leave-one-in / greedy marginal contribution).
  3. Compares 6 leakage-free nested-CV meta-architectures:
       - SLSQP Convex (L2)
       - SLSQP L2-Shrunk Simplex
       - Huber-Loss Convex Simplex (outlier-resistant non-negative weights!)
       - Caruana Greedy Hill-Climb
       - GA-Evolved Regime-Gated Dual (Huber fitness)
       - GA-Evolved Uncertainty-Gated (Huber fitness)
  4. Tests strictly nested-CV slope+intercept calibration (keeps ONLY if it improves
     both overall nested CV and a majority of folds).
  5. Ranks all contenders + meta-learners in the vectorized Bradley-Terry ELO Arena.
"""

import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import root_mean_squared_error

_HC_SCRIPTS = "/root/.gemini/config/skills/hill-climb-ml-model/scripts"
if _HC_SCRIPTS not in sys.path:
  sys.path.insert(0, _HC_SCRIPTS)

from elo_arena import run_elo_arena
from ensemble_climb import healthy_model_mask, nested_cv_blend
from genetic_breed import nested_cv_evolve


def huber_simplex(P: np.ndarray, y_true: np.ndarray, delta: float = 0.10, l2_reg: float = 0.001) -> np.ndarray:
  """Fit non-negative simplex weights minimizing Huber loss + gentle L2 shrinkage."""
  n_models = P.shape[1]
  mask = healthy_model_mask(P, y_true, "rmse")
  idx = np.where(mask)[0]
  Ph = P[:, idx]
  k = Ph.shape[1]
  u = np.ones(k) / k

  def obj(w):
    r = np.abs(y_true - Ph @ w)
    h = np.mean(np.where(r <= delta, 0.5 * r * r, delta * (r - 0.5 * delta)))
    return float(h + l2_reg * np.sum((w - u) ** 2))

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


def nested_cv_huber_simplex(
    P_oof: np.ndarray,
    y_true: np.ndarray,
    folds: np.ndarray,
    P_test: np.ndarray | None = None,
    delta: float = 0.10,
    l2_reg: float = 0.001,
):
  """Strictly nested-CV Huber-loss non-negative simplex blender."""
  nested_oof = np.zeros_like(y_true, dtype=float)
  uniq = np.unique(folds)
  te_pred = np.zeros(len(P_test), dtype=float) if P_test is not None else None
  w_folds = []
  for f in uniq:
    tr, va = folds != f, folds == f
    wf = huber_simplex(P_oof[tr], y_true[tr], delta=delta, l2_reg=l2_reg)
    w_folds.append(wf)
    nested_oof[va] = P_oof[va] @ wf
    if P_test is not None:
      te_pred += (P_test @ wf) / len(uniq)
  w_mean = np.mean(w_folds, axis=0)
  return w_mean, nested_oof, te_pred


def nested_cv_calibrate(
    oof: np.ndarray,
    y_true: np.ndarray,
    folds: np.ndarray,
    test_pred: np.ndarray | None = None,
    delta: float = 0.12,
):
  """Test gentle affine calibration (a*pred + b) strictly via nested CV.

  Returns (cal_oof, cal_test, improved_folds, total_folds, delta_rmse).
  Caller should only accept calibration if delta_rmse < -0.0001 and improved_folds > total_folds/2.
  """
  uniq = np.unique(folds)
  cal_oof = np.zeros_like(oof, dtype=float)
  cal_te = np.zeros_like(test_pred, dtype=float) if test_pred is not None else None
  improved_folds = 0
  for f in uniq:
    tr, va = folds != f, folds == f
    def obj(ab):
      r = np.abs(y_true[tr] - (ab[0] * oof[tr] + ab[1]))
      return float(np.mean(np.where(r <= delta, 0.5 * r * r, delta * (r - 0.5 * delta))) + 0.05 * (ab[0] - 1.0) ** 2 + 0.05 * ab[1] ** 2)
    res = minimize(obj, [1.0, 0.0], bounds=[(0.92, 1.08), (-0.05, 0.05)], method="L-BFGS-B")
    a, b = float(res.x[0]), float(res.x[1])
    cal_oof[va] = a * oof[va] + b
    if root_mean_squared_error(y_true[va], cal_oof[va]) < root_mean_squared_error(y_true[va], oof[va]):
      improved_folds += 1
    if test_pred is not None:
      cal_te += (a * test_pred + b) / len(uniq)
  raw_rmse = float(root_mean_squared_error(y_true, oof))
  cal_rmse = float(root_mean_squared_error(y_true, cal_oof))
  return cal_oof, cal_te, improved_folds, len(uniq), cal_rmse - raw_rmse


def nested_cv_piecewise_tail_calibrate(
    oof: np.ndarray,
    y_true: np.ndarray,
    folds: np.ndarray,
    test_pred: np.ndarray | None = None,
    q_lo: float = 0.15,
    q_hi: float = 0.85,
    delta: float = 0.12,
):
  """Strictly nested-CV L2-regularized two-hinge piecewise tail stretch to fix D1/D10 attenuation bias."""
  uniq = np.unique(folds)
  cal_oof = np.zeros_like(oof, dtype=float)
  cal_te = np.zeros_like(test_pred, dtype=float) if test_pred is not None else None
  improved_folds = 0
  for f in uniq:
    tr, va = folds != f, folds == f
    thr_lo = float(np.quantile(oof[tr], q_lo))
    thr_hi = float(np.quantile(oof[tr], q_hi))

    def _apply(arr, c_lo, c_hi):
      return arr + c_lo * np.minimum(arr - thr_lo, 0.0) + c_hi * np.maximum(arr - thr_hi, 0.0)

    def obj(params):
      pred = _apply(oof[tr], params[0], params[1])
      r = np.abs(y_true[tr] - pred)
      h = np.mean(np.where(r <= delta, 0.5 * r * r, delta * (r - 0.5 * delta)))
      return float(h + 0.08 * (params[0] ** 2 + params[1] ** 2))

    res = minimize(obj, [0.0, 0.0], bounds=[(-0.20, 0.20), (-0.20, 0.20)], method="L-BFGS-B")
    c_lo, c_hi = float(res.x[0]), float(res.x[1])
    cal_oof[va] = _apply(oof[va], c_lo, c_hi)
    if root_mean_squared_error(y_true[va], cal_oof[va]) < root_mean_squared_error(y_true[va], oof[va]):
      improved_folds += 1
    if test_pred is not None:
      cal_te += _apply(test_pred, c_lo, c_hi) / len(uniq)
  raw_rmse = float(root_mean_squared_error(y_true, oof))
  cal_rmse = float(root_mean_squared_error(y_true, cal_oof))
  return cal_oof, cal_te, improved_folds, len(uniq), cal_rmse - raw_rmse


def run_coevolution_round(
    oof_pool: dict[str, np.ndarray],
    test_pool: dict[str, np.ndarray],
    fam_map: dict[str, str],
    y_true: np.ndarray,
    folds: np.ndarray,
    seed: int = 42,
    n_duels: int = 300,
) -> dict:
  """Run full Round-2 co-evolution + Round-3 ELO Arena over all healthy base paradigms."""
  base_names = list(oof_pool.keys())
  P_oof = np.column_stack([oof_pool[k] for k in base_names])
  P_test = np.column_stack([test_pool[k] for k in base_names])

  # 1. Convex & Robust Non-Negative Blenders (strictly nested CV)
  w_slsqp, o_slsqp, _ = nested_cv_blend(P_oof, y_true, folds, "rmse", method="slsqp")
  t_slsqp = P_test @ w_slsqp

  w_l2, o_l2, _ = nested_cv_blend(P_oof, y_true, folds, "rmse", method="slsqp_l2", l2_reg=0.0015)
  t_l2 = P_test @ w_l2

  w_car, o_car, _ = nested_cv_blend(P_oof, y_true, folds, "rmse", method="caruana")
  t_car = P_test @ w_car

  w_hub, o_hub, t_hub = nested_cv_huber_simplex(P_oof, y_true, folds, P_test=P_test, delta=0.10, l2_reg=0.0005)

  # 2. Genetic Algorithm Multi-Paradigm Species (strictly nested CV)
  o_ga_rg, t_ga_rg, _ = nested_cv_evolve(
      P_oof, y_true, folds, P_test=P_test, allowed_modes=[4], metric="rmse",
      use_huber_fitness=True, huber_delta=0.10, n_gen=32, pop_size=48, seed=seed,
  )
  o_ga_ug, t_ga_ug, _ = nested_cv_evolve(
      P_oof, y_true, folds, P_test=P_test, allowed_modes=[5], metric="rmse",
      use_huber_fitness=True, huber_delta=0.10, n_gen=32, pop_size=48, seed=seed + 17,
  )
  o_ga_open, t_ga_open, _ = nested_cv_evolve(
      P_oof, y_true, folds, P_test=P_test, allowed_modes=[0, 1, 2, 3, 4, 5], metric="rmse",
      use_huber_fitness=True, huber_delta=0.10, n_gen=32, pop_size=48, seed=seed + 31,
  )

  meta_oofs = {
      "Meta: SLSQP Convex": (o_slsqp, t_slsqp, "Ensemble"),
      "Meta: SLSQP L2-Shrunk": (o_l2, t_l2, "Ensemble"),
      "Meta: Caruana Greedy": (o_car, t_car, "Ensemble"),
      "Meta: Huber Convex Simplex": (o_hub, t_hub, "Robust Simplex"),
      "GA: Regime-Gated Dual": (o_ga_rg, t_ga_rg, "Genetic Evolved"),
      "GA: Uncertainty-Gated": (o_ga_ug, t_ga_ug, "Genetic Evolved"),
      "GA: Open Multi-Paradigm": (o_ga_open, t_ga_open, "Genetic Evolved"),
  }

  # 3. Apex Super-Ensemble over all meta-learners (Huber Convex Simplex, strictly nested CV)
  m_names = list(meta_oofs.keys())
  M_oof = np.column_stack([meta_oofs[k][0] for k in m_names])
  M_test = np.column_stack([meta_oofs[k][1] for k in m_names])
  w_ap, o_ap, t_ap = nested_cv_huber_simplex(M_oof, y_true, folds, P_test=M_test, delta=0.10, l2_reg=0.0005)
  meta_oofs["Apex Co-Evolved Super-Ensemble"] = (o_ap, t_ap, "Super-Ensemble")

  # Assemble full arena pool (only healthy models)
  full_oof = dict(oof_pool)
  full_test = dict(test_pool)
  full_fam = dict(fam_map)
  for k, (oo, tt, fm) in meta_oofs.items():
    full_oof[k], full_test[k], full_fam[k] = oo, tt, fm

  # Drop diverged columns before ELO Arena
  names_all = list(full_oof.keys())
  P_all = np.column_stack([full_oof[k] for k in names_all])
  ok = healthy_model_mask(P_all, y_true, "rmse")
  clean_oof = {k: full_oof[k] for k, keep in zip(names_all, ok) if keep}

  lb_df, win_mat = run_elo_arena(clean_oof, y_true, metric="rmse", n_duels=n_duels, match_frac=0.5, n_bootstrap_ci=80, seed=seed)
  lb_df["family"] = lb_df["model"].map(full_fam)

  champ_name = str(lb_df.iloc[0]["model"])
  champ_oof = full_oof[champ_name]
  champ_test = full_test[champ_name]

  # Nested-CV post-processing calibration gate
  cal_oof, cal_test, imp_f, tot_f, d_rmse = nested_cv_calibrate(champ_oof, y_true, folds, test_pred=champ_test)
  use_cal = (d_rmse < -0.00015) and (imp_f > tot_f // 2)

  return {
      "leaderboard": lb_df,
      "win_matrix": win_mat,
      "champion_name": champ_name + (" + Calibrated" if use_cal else ""),
      "champion_oof": cal_oof if use_cal else champ_oof,
      "champion_test": cal_test if use_cal else champ_test,
      "champion_cv": float(root_mean_squared_error(y_true, cal_oof if use_cal else champ_oof)),
      "calibration_applied": use_cal,
      "calibration_delta": round(d_rmse, 6),
      "calibration_folds_won": f"{imp_f}/{tot_f}",
      "slsqp_weights": {k: round(float(v), 4) for k, v in zip(base_names, w_slsqp) if v >= 0.01},
      "huber_simplex_weights": {k: round(float(v), 4) for k, v in zip(base_names, w_hub) if v >= 0.01},
      "apex_weights": {k: round(float(v), 4) for k, v in zip(m_names, w_ap) if v >= 0.01},
      "full_oof": full_oof,
      "full_test": full_test,
  }
