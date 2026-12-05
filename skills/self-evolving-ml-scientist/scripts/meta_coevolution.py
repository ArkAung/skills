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
from sklearn.model_selection import StratifiedKFold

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


def _softmax_rows(Z: np.ndarray) -> np.ndarray:
  Zs = Z - np.max(Z, axis=1, keepdims=True)
  E = np.exp(np.clip(Zs, -30.0, 30.0))
  return E / np.maximum(np.sum(E, axis=1, keepdims=True), 1e-12)


def context_softmax_simplex(
    P: np.ndarray,
    y_true: np.ndarray,
    C: np.ndarray,
    delta: float = 0.10,
    l2_B: float = 0.08,
    l2_a: float = 0.002,
    w_prior: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  """Fit Feature-Weighted Softmax Convex Stacker W(x) = softmax(a + C @ B^T)."""
  N, M = P.shape
  D = C.shape[1]
  mask = healthy_model_mask(P, y_true, "rmse")
  idx = np.where(mask)[0]
  Ph = P[:, idx]
  K = Ph.shape[1]

  c_mu = np.mean(C, axis=0)
  c_sd = np.maximum(np.std(C, axis=0), 1e-4)
  Cn = np.clip((C - c_mu) / c_sd, -3.0, 3.0)

  if w_prior is None:
    wh0 = huber_simplex(P, y_true, delta=delta, l2_reg=0.001)[idx]
  else:
    wh0 = np.asarray(w_prior, dtype=float)[idx]
  wh0 = np.maximum(wh0, 1e-3)
  wh0 = wh0 / np.sum(wh0)
  a0 = np.log(wh0)
  a0 = a0 - np.mean(a0)

  def _obj_grad(theta):
    a = theta[:K]
    B = theta[K:].reshape(K, D)
    Z = a[None, :] + Cn @ B.T
    W = _softmax_rows(Z)
    y_hat = np.sum(W * Ph, axis=1)
    r = y_hat - y_true
    abs_r = np.abs(r)
    loss_data = float(np.mean(np.where(abs_r <= delta, 0.5 * r * r, delta * (abs_r - 0.5 * delta))))
    reg = float(l2_a * np.sum((a - a0) ** 2) + l2_B * np.sum(B * B))

    g_y = np.where(abs_r <= delta, r, delta * np.sign(r)) / float(N)
    G_Z = g_y[:, None] * W * (Ph - y_hat[:, None])
    grad_a = np.sum(G_Z, axis=0) + 2.0 * l2_a * (a - a0)
    grad_B = G_Z.T @ Cn + 2.0 * l2_B * B
    return loss_data + reg, np.concatenate([grad_a, grad_B.ravel()])

  theta0 = np.concatenate([a0, np.zeros(K * D, dtype=float)])
  bounds = [(-8.0, 8.0)] * K + [(-2.5, 2.5)] * (K * D)
  res = minimize(_obj_grad, theta0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 220, "ftol": 1e-10})
  a_fit = res.x[:K]
  B_fit = res.x[K:].reshape(K, D)
  return idx, a_fit, B_fit, c_mu, c_sd


def _predict_context_simplex(P: np.ndarray, C: np.ndarray, idx: np.ndarray, a: np.ndarray, B: np.ndarray, c_mu: np.ndarray, c_sd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  Cn = np.clip((C - c_mu) / c_sd, -3.0, 3.0)
  W_k = _softmax_rows(a[None, :] + Cn @ B.T)
  W_full = np.zeros((P.shape[0], P.shape[1]), dtype=float)
  W_full[:, idx] = W_k
  return np.sum(W_k * P[:, idx], axis=1), W_full


def nested_cv_context_simplex(
    P_oof: np.ndarray,
    y_true: np.ndarray,
    folds: np.ndarray,
    C_oof: np.ndarray,
    P_test: np.ndarray | None = None,
    C_test: np.ndarray | None = None,
    delta: float = 0.10,
    reg_grid: tuple[float, ...] = (0.04, 0.12, 0.35, 1.0),
    seed: int = 42,
):
  """Strictly nested-CV Feature-Weighted Softmax Convex Stacker with inner CV reg tuning."""
  uniq = np.unique(folds)
  nested_oof = np.zeros_like(y_true, dtype=float)
  te_pred = np.zeros(len(P_test), dtype=float) if P_test is not None else None
  W_oof = np.zeros_like(P_oof, dtype=float)
  W_te = np.zeros_like(P_test, dtype=float) if P_test is not None else None
  chosen_regs = []

  for f in uniq:
    tr, va = folds != f, folds == f
    P_tr, y_tr, C_tr = P_oof[tr], y_true[tr], C_oof[tr]
    w_hub = huber_simplex(P_tr, y_tr, delta=delta, l2_reg=0.001)

    # Inner 5-fold CV to tune l2_B cleanly inside outer training fold
    yb = np.clip((y_tr - y_tr.min()) / max(y_tr.max() - y_tr.min(), 1e-6) * 4.99, 0, 4).astype(int)
    in_skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed + int(f))
    best_reg, best_in_rmse = float(reg_grid[-1]), float("inf")
    in_splits = list(in_skf.split(P_tr, yb))
    for l2_B in reg_grid:
      p_in = np.zeros(len(y_tr), dtype=float)
      for itr, iva in in_splits:
        idx, a_f, B_f, mu_f, sd_f = context_softmax_simplex(P_tr[itr], y_tr[itr], C_tr[itr], delta=delta, l2_B=float(l2_B), w_prior=w_hub)
        p_in[iva], _ = _predict_context_simplex(P_tr[iva], C_tr[iva], idx, a_f, B_f, mu_f, sd_f)
      sc_in = float(root_mean_squared_error(y_tr, p_in))
      if sc_in < best_in_rmse:
        best_in_rmse, best_reg = sc_in, float(l2_B)
    chosen_regs.append(best_reg)

    idx, a_f, B_f, mu_f, sd_f = context_softmax_simplex(P_tr, y_tr, C_tr, delta=delta, l2_B=best_reg, w_prior=w_hub)
    nested_oof[va], W_oof[va] = _predict_context_simplex(P_oof[va], C_oof[va], idx, a_f, B_f, mu_f, sd_f)
    if P_test is not None and C_test is not None:
      pt_f, Wt_f = _predict_context_simplex(P_test, C_test, idx, a_f, B_f, mu_f, sd_f)
      te_pred += pt_f / len(uniq)
      W_te += Wt_f / len(uniq)
  return nested_oof, te_pred, W_oof, W_te, chosen_regs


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
    context_oof: np.ndarray | None = None,
    context_test: np.ndarray | None = None,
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
  fwls_regs = []
  if context_oof is not None and context_test is not None:
    o_ctx, t_ctx, _, _, fwls_regs = nested_cv_context_simplex(
        P_oof, y_true, folds, context_oof, P_test=P_test, C_test=context_test, delta=0.10, seed=seed,
    )
    meta_oofs["Meta: Context-Simplex FWLS"] = (o_ctx, t_ctx, "Context FWLS")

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
