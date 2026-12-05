#!/usr/bin/env python3
"""Reusable Nested-CV Multi-Paradigm Genetic Algorithm Model-Combo Breeder.

Evolves novel model-combination paradigms over cached Out-Of-Fold (OOF)
predictions under strict nested K-fold CV to prevent meta-overfitting:
  Paradigm Genes:
    0: Arithmetic Blend
    1: Generalized Power-Mean (evolvable exponent p)
    2: Transform-Space Hybrid (expm1/log1p blend for log-targets, or logit blend for probs)
    3: Trimmed Outlier-Resistant Consensus (drops extreme per-row predictions)
    4: Regime-Gated Dual-Genome (separate low vs high target-regime weights + sigmoid gate)
    5: Uncertainty-Gated Disagreement Blend (dynamically shifts weights when tree models disagree)

Supports both exact metric fitness and Huber-robust fitness (--huber-fitness)
for outlier-prone regression problems.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import log_loss, mean_absolute_error, roc_auc_score, root_mean_squared_error

PARADIGM_NAMES = {
    0: "Arithmetic Blend",
    1: "Power-Mean",
    2: "Transform-Space Hybrid",
    3: "Trimmed Consensus",
    4: "Regime-Gated Dual",
    5: "Uncertainty-Gated",
}


def metric_loss(y_true: np.ndarray, y_pred: np.ndarray, metric: str = "rmse") -> float:
  if metric == "rmse":
    return float(root_mean_squared_error(y_true, y_pred))
  if metric == "mae":
    return float(mean_absolute_error(y_true, y_pred))
  if metric == "logloss":
    return float(log_loss(y_true, np.clip(y_pred, 1e-7, 1.0 - 1e-7)))
  if metric == "auc":
    return -float(roc_auc_score(y_true, y_pred))
  raise ValueError(f"Unsupported metric: {metric}")


def huber_loss(y_true: np.ndarray, y_pred: np.ndarray, delta: float = 0.12) -> float:
  r = np.abs(y_true - y_pred)
  return float(np.mean(np.where(r <= delta, 0.5 * r * r, delta * (r - 0.5 * delta))))


def _healthy_mask(P: np.ndarray, y_true: np.ndarray, metric: str, max_loss_ratio: float = 2.5) -> np.ndarray:
  """Filter out diverged/non-finite base models before GA seeding & disagreement stats."""
  n_models = P.shape[1]
  losses = np.array([
      metric_loss(y_true, P[:, i], metric) if np.all(np.isfinite(P[:, i])) else np.inf
      for i in range(n_models)
  ])
  finite = np.isfinite(losses) & (losses < 1e9)
  if not np.any(finite):
    return np.ones(n_models, dtype=bool)
  if metric == "auc":
    mask = finite & (losses < -0.50)
  else:
    med = float(np.median(losses[finite]))
    const_loss = metric_loss(y_true, np.full_like(y_true, float(np.mean(y_true)), dtype=float), metric)
    mask = finite & (losses <= max(max_loss_ratio * med, 1.5 * const_loss))
  if not np.any(mask):
    mask = np.zeros(n_models, dtype=bool)
    mask[int(np.argmin(losses))] = True
  return mask


def _slsqp_seed(P: np.ndarray, y_true: np.ndarray, metric: str) -> np.ndarray:
  m = P.shape[1]
  mask = _healthy_mask(P, y_true, metric)
  idx = np.where(mask)[0]
  Ph = P[:, idx]
  k = Ph.shape[1]
  w0 = np.ones(k) / k
  res = minimize(
      lambda w: metric_loss(y_true, Ph @ w, metric),
      w0,
      method="SLSQP",
      bounds=[(0.0, 1.0)] * k,
      constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
      options={"ftol": 1e-9, "maxiter": 300},
  )
  wh = np.clip(res.x, 0.0, 1.0)
  wh = wh / max(wh.sum(), 1e-12)
  w_full = np.zeros(m, dtype=float)
  w_full[idx] = wh
  return w_full


def eval_genome(
    genome: dict,
    P: np.ndarray,
    disagree_idx: list[int],
    consensus: np.ndarray,
    is_prob: bool = False,
) -> np.ndarray:
  mode = genome["mode"]
  w = np.maximum(genome["w"], 0.0)
  w = w / max(w.sum(), 1e-12)

  if mode == 0:
    return P @ w

  if mode == 1:
    p = float(genome["param1"])
    P_pos = np.maximum(P, 1e-5)
    if abs(p) < 0.05:
      return np.exp(np.log(P_pos) @ w)
    return np.power(np.maximum(np.power(P_pos, p) @ w, 1e-12), 1.0 / p)

  if mode == 2:
    alpha = float(np.clip(genome["param1"], 0.0, 1.0))
    if is_prob:
      Pc = np.clip(P, 1e-6, 1.0 - 1e-6)
      logits = np.log(Pc / (1.0 - Pc)) @ w
      trans_blend = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))
    else:
      trans_blend = np.log1p(np.maximum(np.expm1(np.clip(P, -5.0, 18.0)) @ w, 1e-6))
    return alpha * trans_blend + (1.0 - alpha) * (P @ w)

  if mode == 3:
    k_trim = int(np.clip(round(genome["param1"]), 1, max(1, min(2, P.shape[1] // 4))))
    order = np.argsort(P, axis=1)
    W = np.broadcast_to(w, P.shape).copy()
    rows = np.arange(P.shape[0])[:, None]
    W[rows, order[:, :k_trim]] = 0.0
    W[rows, order[:, -k_trim:]] = 0.0
    ws = W.sum(axis=1, keepdims=True)
    W = np.where(ws > 1e-12, W / np.maximum(ws, 1e-12), w[None, :])
    return np.sum(W * P, axis=1)

  if mode == 4:
    w2 = np.maximum(genome["w2"], 0.0)
    w2 = w2 / max(w2.sum(), 1e-12)
    thr = float(genome["param1"])
    temp = max(float(genome["param2"]), 0.05)
    gate = 1.0 / (1.0 + np.exp(-np.clip((consensus - thr) / temp, -20.0, 20.0)))
    return (1.0 - gate) * (P @ w) + gate * (P @ w2)

  w2 = np.maximum(genome["w2"], 0.0)
  w2 = w2 / max(w2.sum(), 1e-12)
  disagree = np.std(P[:, disagree_idx], axis=1) if len(disagree_idx) >= 2 else np.std(P, axis=1)
  d_thr = float(genome["param1"])
  d_temp = max(float(genome["param2"]), 0.005)
  gate = 1.0 / (1.0 + np.exp(-np.clip((disagree - d_thr) / d_temp, -20.0, 20.0)))
  return (1.0 - gate) * (P @ w) + gate * (P @ w2)


def _random_genome(rng, n_models, allowed_modes, cons_med, cons_std, dis_med, w_seed=None):
  mode = int(rng.choice(allowed_modes))
  if w_seed is not None and rng.random() < 0.55:
    w = np.clip(w_seed + rng.normal(0.0, 0.06, size=n_models), 0.0, 1.0)
  else:
    w = rng.dirichlet(np.full(n_models, 0.4))
  w = w / max(w.sum(), 1e-12)
  w2 = np.clip(w + rng.normal(0.0, 0.08, size=n_models), 0.0, 1.0)
  w2 = w2 / max(w2.sum(), 1e-12)

  if mode == 1:
    p1, p2 = float(rng.uniform(-1.5, 3.5)), 0.0
  elif mode == 2:
    p1, p2 = float(rng.uniform(0.0, 1.0)), 0.0
  elif mode == 3:
    p1, p2 = float(rng.choice([1.0, 2.0])), 0.0
  elif mode == 4:
    p1, p2 = float(cons_med + rng.normal(0.0, 0.35 * max(cons_std, 0.1))), float(rng.uniform(0.1, 0.5) * max(cons_std, 0.2))
  elif mode == 5:
    p1, p2 = float(dis_med * rng.uniform(0.6, 2.2)), float(max(dis_med * rng.uniform(0.2, 1.0), 0.008))
  else:
    p1, p2 = 0.0, 0.0
  return {"mode": mode, "w": w, "w2": w2, "param1": p1, "param2": p2}


def _crossover_mutate(rng, g1, g2, allowed_modes, mut_scale=0.05):
  alpha = float(rng.uniform(0.15, 0.85))
  mode = g1["mode"] if rng.random() < 0.6 else g2["mode"]
  if rng.random() < 0.10 and len(allowed_modes) > 1:
    mode = int(rng.choice(allowed_modes))

  w = alpha * g1["w"] + (1.0 - alpha) * g2["w"]
  w2 = alpha * g1["w2"] + (1.0 - alpha) * g2["w2"]
  if rng.random() < 0.8:
    w = np.clip(w + rng.normal(0.0, mut_scale, size=len(w)), 0.0, 1.0)
  if rng.random() < 0.25:
    w[int(rng.integers(0, len(w)))] = 0.0
  w = w / max(w.sum(), 1e-12)

  if rng.random() < 0.7:
    w2 = np.clip(w2 + rng.normal(0.0, mut_scale, size=len(w2)), 0.0, 1.0)
  w2 = w2 / max(w2.sum(), 1e-12)

  p1 = g1["param1"] if mode == g1["mode"] else g2["param1"]
  p2 = g1["param2"] if mode == g1["mode"] else g2["param2"]
  if mode in (1, 2, 4, 5) and rng.random() < 0.5:
    p1 = float(p1 + rng.normal(0.0, 0.08 if mode != 5 else 0.008))
    if mode in (4, 5):
      p2 = float(max(0.01, p2 + rng.normal(0.0, 0.04 if mode == 4 else 0.004)))
  return {"mode": mode, "w": w, "w2": w2, "param1": p1, "param2": p2}


def evolve_combos(
    P: np.ndarray,
    y_true: np.ndarray,
    allowed_modes: list[int] | None = None,
    metric: str = "rmse",
    use_huber_fitness: bool = False,
    huber_delta: float = 0.12,
    disagree_idx: list[int] | None = None,
    n_gen: int = 35,
    pop_size: int = 56,
    seed: int = 42,
    track_history: bool = False,
):
  """Run Genetic Algorithm evolution and return (best_genome, best_fitness, history_rows)."""
  rng = np.random.default_rng(seed)
  modes = allowed_modes or [0, 1, 2, 3, 4, 5]
  d_idx = disagree_idx if disagree_idx is not None else list(range(P.shape[1]))
  is_prob = metric in ("logloss", "auc")

  consensus = np.median(P, axis=1)
  cons_med, cons_std = float(np.median(consensus)), float(np.std(consensus))
  dis_med = float(np.median(np.std(P[:, d_idx], axis=1))) if len(d_idx) >= 2 else float(np.median(np.std(P, axis=1)))

  w_seed = _slsqp_seed(P, y_true, metric)
  pop = [_random_genome(rng, P.shape[1], modes, cons_med, cons_std, dis_med, w_seed=w_seed) for _ in range(pop_size)]
  for idx_m, m in enumerate(modes):
    if idx_m < pop_size:
      g_s = _random_genome(rng, P.shape[1], [m], cons_med, cons_std, dis_med, w_seed=w_seed)
      g_s["w"], g_s["w2"] = w_seed.copy(), w_seed.copy()
      pop[idx_m] = g_s

  history = []
  best_genome, best_fit = None, float("inf")

  for gen in range(n_gen):
    preds = [eval_genome(g, P, d_idx, consensus, is_prob=is_prob) for g in pop]
    fits = np.array([
        huber_loss(y_true, p, delta=huber_delta) if (use_huber_fitness and not is_prob) else metric_loss(y_true, p, metric)
        for p in preds
    ])
    metric_vals = fits if not (use_huber_fitness and not is_prob) else np.array([metric_loss(y_true, p, metric) for p in preds])
    order = np.argsort(fits)
    if fits[order[0]] < best_fit:
      best_fit = float(fits[order[0]])
      best_genome = pop[order[0]]

    if track_history:
      top10_m = [pop[i]["mode"] for i in order[:10]]
      row = {
          "generation": gen,
          "best_fitness": float(fits[order[0]]),
          "best_metric": float(-metric_vals[order[0]] if metric == "auc" else metric_vals[order[0]]),
          "top10_mean_metric": float(-np.mean(metric_vals[order[:10]]) if metric == "auc" else np.mean(metric_vals[order[:10]])),
          "pop_median_metric": float(-np.median(metric_vals) if metric == "auc" else np.median(metric_vals)),
          "best_paradigm": PARADIGM_NAMES[pop[order[0]]["mode"]],
      }
      for m_id, m_name in PARADIGM_NAMES.items():
        row[f"share_{m_name}"] = float(top10_m.count(m_id) / 10.0 * 100.0)
      history.append(row)

    new_pop = [pop[i] for i in order[:6]]
    mut_scale = 0.06 * (0.94**gen) + 0.008
    while len(new_pop) < pop_size:
      t1 = rng.choice(pop_size, size=4, replace=False)
      t2 = rng.choice(pop_size, size=4, replace=False)
      p1 = pop[t1[int(np.argmin(fits[t1]))]]
      p2 = pop[t2[int(np.argmin(fits[t2]))]]
      new_pop.append(_crossover_mutate(rng, p1, p2, modes, mut_scale=mut_scale))
    pop = new_pop

  return best_genome, best_fit, history


def nested_cv_evolve(
    P_oof: np.ndarray,
    y_true: np.ndarray,
    folds: np.ndarray,
    P_test: np.ndarray | None = None,
    allowed_modes: list[int] | None = None,
    metric: str = "rmse",
    use_huber_fitness: bool = False,
    huber_delta: float = 0.12,
    n_gen: int = 32,
    pop_size: int = 50,
    seed: int = 42,
):
  """Run Genetic Algorithm strictly inside nested K-fold CV and return (nested_oof, test_pred, fold_paradigms)."""
  is_prob = metric in ("logloss", "auc")
  healthy = _healthy_mask(P_oof, y_true, metric)
  P_oof_h = P_oof[:, healthy]
  P_test_h = P_test[:, healthy] if P_test is not None else None

  d_idx = list(range(P_oof_h.shape[1]))
  cons_oof = np.median(P_oof_h, axis=1)
  cons_test = np.median(P_test_h, axis=1) if P_test_h is not None else None

  nested_oof = np.zeros_like(y_true, dtype=float)
  uniq_folds = np.unique(folds)
  test_pred = np.zeros(len(P_test_h), dtype=float) if P_test_h is not None else None
  fold_modes = []

  for f in uniq_folds:
    tr, va = folds != f, folds == f
    g_f, _, _ = evolve_combos(
        P_oof_h[tr], y_true[tr], allowed_modes=allowed_modes, metric=metric,
        use_huber_fitness=use_huber_fitness, huber_delta=huber_delta,
        disagree_idx=d_idx, n_gen=n_gen, pop_size=pop_size, seed=seed + int(f),
    )
    fold_modes.append(PARADIGM_NAMES[g_f["mode"]])
    nested_oof[va] = eval_genome(g_f, P_oof_h[va], d_idx, cons_oof[va], is_prob=is_prob)
    if P_test_h is not None:
      test_pred += eval_genome(g_f, P_test_h, d_idx, cons_test, is_prob=is_prob) / len(uniq_folds)

  return nested_oof, test_pred, fold_modes


def main():
  parser = argparse.ArgumentParser(description="Nested-CV Genetic Algorithm model-combo breeder.")
  parser.add_argument("--oof-dir", required=True, help="Directory with oof_*.npy files")
  parser.add_argument("--y-true", required=True, help="Path to y_true.npy")
  parser.add_argument("--folds", required=True, help="Path to cv_folds.npy")
  parser.add_argument("--metric", default="rmse", choices=["rmse", "mae", "logloss", "auc"])
  parser.add_argument("--huber-fitness", action="store_true", help="Optimize Huber-robust fitness for regression")
  parser.add_argument("--modes", nargs="*", type=int, default=[0, 1, 2, 3, 4, 5], help="Allowed paradigm IDs (0..5)")
  parser.add_argument("--generations", type=int, default=35)
  parser.add_argument("--pop-size", type=int, default=56)
  parser.add_argument("--out-history", default="/content/genetic_evolution_history.csv")
  args = parser.parse_args()

  oof_dir = Path(args.oof_dir)
  y_true = np.load(args.y_true)
  folds = np.load(args.folds)
  files = sorted([p for p in oof_dir.glob("oof_*.npy") if "baseline" not in p.name])
  P = np.column_stack([np.load(p) for p in files])

  nested_oof, _, fold_modes = nested_cv_evolve(
      P, y_true, folds, allowed_modes=args.modes, metric=args.metric,
      use_huber_fitness=args.huber_fitness, n_gen=args.generations, pop_size=args.pop_size,
  )
  _, _, hist = evolve_combos(
      P, y_true, allowed_modes=args.modes, metric=args.metric,
      use_huber_fitness=args.huber_fitness, n_gen=args.generations, pop_size=args.pop_size, track_history=True,
  )
  pd.DataFrame(hist).to_csv(args.out_history, index=False)
  sc = metric_loss(y_true, nested_oof, args.metric)
  print(json.dumps({
      "n_models": len(files),
      "nested_cv_score": -sc if args.metric == "auc" else sc,
      "fold_paradigms": fold_modes,
      "history_csv": args.out_history,
  }, indent=2))


if __name__ == "__main__":
  main()
