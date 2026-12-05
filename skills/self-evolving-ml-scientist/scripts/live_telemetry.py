#!/usr/bin/env python3
"""Atomic Live Telemetry & Pareto Frontier Tracker for Concurrent TPU + CPU Swarms.

Uses fcntl.flock + temp-file os.replace so concurrent JAX-TPU (colab exec) and
CPU (colab ssh) workers can safely update a single JSON dashboard state without
race conditions or partial writes.
"""

from __future__ import annotations

import contextlib
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import time
from typing import Any


def _utc_now() -> str:
  return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _default_state() -> dict[str, Any]:
  return {
      "meta": {
          "updated_at_utc": _utc_now(),
          "cycle": "cycle5",
          "phase": "initializing",
          "status": "idle",
          "accelerator": "Colab TPU v5e-1 + 24-vCPU",
          "best_cv_rmse": None,
          "prev_best_cv_rmse": 0.10943,
          "best_lb_rmse": 0.11810,
          "best_lb_rank": None,
          "daily_submissions_used": 9,
          "daily_submissions_limit": 10,
      },
      "workers": {},
      "models": {},
      "pareto_frontier": {
          "diversity_front": [],
          "stability_front": [],
      },
      "evolution": {
          "ga_generations": [],
          "map_elites_grid": {},
          "es_tailguard": {},
          "nsga2_front": [],
      },
      "elo_arena": {
          "n_models": 0,
          "n_duels": 0,
          "total_comparisons": 0,
          "rankings": [],
          "top_duel_matrix": {"models": [], "win_pct": []},
      },
      "bandit": {
          "algorithm": "ThompsonSampling+UCB",
          "families": [],
          "history": [],
      },
      "residual_archaeology": {
          "adv_auc": None,
          "top1pct_mse_share": None,
          "worst_pockets": [],
          "decile_bias": [],
      },
      "kaggle_submissions": [],
      "events": [],
  }


def compute_2d_pareto_front(
    items: list[dict[str, Any]],
    x_key: str,
    y_key: str,
    minimize_x: bool = True,
    minimize_y: bool = True,
) -> list[dict[str, Any]]:
  """Return non-dominated 2D Pareto frontier sorted ascending along x_key (when minimize_x)."""
  valid = [
      dict(it)
      for it in items
      if it.get(x_key) is not None and it.get(y_key) is not None
  ]
  if not valid:
    return []

  sx = 1.0 if minimize_x else -1.0
  sy = 1.0 if minimize_y else -1.0
  valid.sort(key=lambda r: (sx * float(r[x_key]), sy * float(r[y_key])))

  front: list[dict[str, Any]] = []
  best_sy = float("inf")
  for row in valid:
    cur_sy = sy * float(row[y_key])
    # Strictly better on second objective (within small tie tolerance if exact x matches handled by strict <)
    if not front or cur_sy < best_sy - 1e-12:
      front.append(row)
      best_sy = cur_sy
  return front


class LiveSwarmTracker:
  """Process-safe atomic JSON state tracker for distributed ML swarm runs."""

  def __init__(self, path: str | Path = "/content/hp_swarm/live_status.json"):
    self.path = Path(path)
    self.lock_path = self.path.with_suffix(self.path.suffix + ".lock")
    self.path.parent.mkdir(parents=True, exist_ok=True)

  @contextlib.contextmanager
  def _locked(self):
    self.path.parent.mkdir(parents=True, exist_ok=True)
    with open(self.lock_path, "a+", encoding="utf-8") as lfh:
      fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
      try:
        state = self._read_unlocked()
        yield state
        state.setdefault("meta", {})["updated_at_utc"] = _utc_now()
        self._write_unlocked(state)
      finally:
        fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)

  def _read_unlocked(self) -> dict[str, Any]:
    base = _default_state()
    if self.path.exists():
      try:
        loaded = json.loads(self.path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
          for k, v in loaded.items():
            if isinstance(v, dict) and isinstance(base.get(k), dict):
              base[k].update(v)
            else:
              base[k] = v
      except Exception:
        pass
    return base

  def _write_unlocked(self, state: dict[str, Any]) -> None:
    tmp_path = self.path.with_name(f".{self.path.name}.{os.getpid()}.tmp")
    tmp_path.write_text(json.dumps(state, indent=2, default=str), encoding="utf-8")
    os.replace(tmp_path, self.path)

  def read(self) -> dict[str, Any]:
    with open(self.lock_path, "a+", encoding="utf-8") as lfh:
      fcntl.flock(lfh.fileno(), fcntl.LOCK_SH)
      try:
        return self._read_unlocked()
      finally:
        fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)

  def _append_event(self, state: dict[str, Any], device: str, message: str) -> None:
    events = state.setdefault("events", [])
    stamp = _utc_now()
    events.append({"timestamp_utc": stamp, "device": device, "message": message, "formatted": f"[{stamp}] [{device}] {message}"})
    if len(events) > 50:
      state["events"] = events[-50:]

  def _recompute_pareto_in_state(self, state: dict[str, Any]) -> None:
    models = state.setdefault("models", {})
    rows = []
    for name, info in models.items():
      row = {"model": name}
      row.update(info)
      rows.append(row)

    div_front = compute_2d_pareto_front(
        rows, x_key="cv_rmse", y_key="res_corr_vs_best_gbdt", minimize_x=True, minimize_y=True
    )
    stab_front = compute_2d_pareto_front(
        rows, x_key="cv_rmse", y_key="fold_std", minimize_x=True, minimize_y=True
    )
    div_names = {r["model"] for r in div_front}
    stab_names = {r["model"] for r in stab_front}

    for name, info in models.items():
      info["is_pareto_diversity"] = name in div_names
      info["is_pareto_stability"] = name in stab_names

    state["pareto_frontier"] = {
        "diversity_front": [
            {
                "model": r["model"],
                "family": r.get("family"),
                "device": r.get("device"),
                "cv_rmse": r.get("cv_rmse"),
                "res_corr_vs_best_gbdt": r.get("res_corr_vs_best_gbdt"),
                "elo": r.get("elo"),
            }
            for r in div_front
        ],
        "stability_front": [
            {
                "model": r["model"],
                "family": r.get("family"),
                "device": r.get("device"),
                "cv_rmse": r.get("cv_rmse"),
                "fold_std": r.get("fold_std"),
                "elo": r.get("elo"),
            }
            for r in stab_front
        ],
    }

    # Keep meta.best_cv_rmse synced to best standalone or ensemble CV recorded so far
    best_candidates = [float(r["cv_rmse"]) for r in rows if r.get("cv_rmse") is not None]
    for r in state.get("elo_arena", {}).get("rankings", []):
      if r.get("cv_rmse") is not None:
        best_candidates.append(float(r["cv_rmse"]))
    if best_candidates:
      state.setdefault("meta", {})["best_cv_rmse"] = round(min(best_candidates), 6)

  def recompute_pareto(self) -> dict[str, Any]:
    with self._locked() as state:
      self._recompute_pareto_in_state(state)
      return state["pareto_frontier"]

  def set_meta(self, **kwargs: Any) -> None:
    with self._locked() as state:
      meta = state.setdefault("meta", {})
      for k, v in kwargs.items():
        if v is not None:
          meta[k] = v

  def log_event(self, device: str, message: str) -> None:
    with self._locked() as state:
      self._append_event(state, device, message)

  def start_worker(
      self,
      worker_id: str,
      name: str,
      device: str,
      total: int = 1,
      current_step: str = "Initializing",
      cycle: str | None = None,
      phase: str | None = None,
  ) -> None:
    now_iso = _utc_now()
    with self._locked() as state:
      workers = state.setdefault("workers", {})
      workers[worker_id] = {
          "name": name,
          "device": device,
          "state": "running",
          "current_step": current_step,
          "done": 0,
          "total": int(max(1, total)),
          "started_at": now_iso,
          "started_epoch": time.time(),
          "updated_at": now_iso,
          "elapsed_s": 0.0,
          "last_metric": None,
      }
      if cycle:
        state["meta"]["cycle"] = cycle
      if phase:
        state["meta"]["phase"] = phase
      state["meta"]["status"] = "running"
      self._append_event(state, device, f"{name} started: {current_step} (0/{total})")

  def update_worker(
      self,
      worker_id: str,
      done: int | None = None,
      total: int | None = None,
      current_step: str | None = None,
      last_metric: str | float | None = None,
      state_str: str = "running",
  ) -> None:
    now_iso = _utc_now()
    with self._locked() as state:
      workers = state.setdefault("workers", {})
      w = workers.setdefault(worker_id, {
          "name": worker_id,
          "device": "unknown",
          "state": state_str,
          "current_step": current_step or "",
          "done": 0,
          "total": int(max(1, total or 1)),
          "started_at": now_iso,
          "started_epoch": time.time(),
          "updated_at": now_iso,
          "elapsed_s": 0.0,
          "last_metric": None,
      })
      if done is not None:
        w["done"] = int(done)
      if total is not None:
        w["total"] = int(max(1, total))
      if current_step is not None:
        w["current_step"] = current_step
      if last_metric is not None:
        w["last_metric"] = last_metric
      w["state"] = state_str
      w["updated_at"] = now_iso
      start_ep = float(w.get("started_epoch", time.time()))
      w["elapsed_s"] = round(max(0.0, time.time() - start_ep), 1)
      any_running = any(v.get("state") == "running" for v in workers.values())
      state["meta"]["status"] = "running" if any_running else "idle"

  def finish_worker(
      self,
      worker_id: str,
      last_metric: str | float | None = None,
      state_str: str = "completed",
      message: str | None = None,
  ) -> None:
    now_iso = _utc_now()
    with self._locked() as state:
      workers = state.setdefault("workers", {})
      w = workers.get(worker_id)
      if w is not None:
        w["state"] = state_str
        w["done"] = w.get("total", 1) if state_str == "completed" else w.get("done", 0)
        w["updated_at"] = now_iso
        w["elapsed_s"] = round(max(0.0, time.time() - float(w.get("started_epoch", time.time()))), 1)
        if last_metric is not None:
          w["last_metric"] = last_metric
        if message:
          w["current_step"] = message
        device = w.get("device", "worker")
        name = w.get("name", worker_id)
      else:
        device = "worker"
        name = worker_id
      any_running = any(v.get("state") == "running" for v in workers.values())
      state["meta"]["status"] = "running" if any_running else "completed"
      self._append_event(state, device, message or f"{name} finished ({state_str})")

  def record_model(
      self,
      model_name: str,
      family: str,
      device: str,
      cv_rmse: float,
      target_space: str = "y_log",
      fold_std: float | None = None,
      res_corr_vs_best_gbdt: float | None = None,
      runtime_s: float = 0.0,
      cycle: str = "cycle5",
      elo: float | None = None,
      elo_ci_lo: float | None = None,
      elo_ci_hi: float | None = None,
      win_rate_pct: float | None = None,
      ensemble_weight: float | None = None,
      log_event_msg: bool = True,
  ) -> None:
    with self._locked() as state:
      models = state.setdefault("models", {})
      prev = models.get(model_name, {})
      entry = {
          "family": family,
          "device": device,
          "target_space": target_space,
          "cv_rmse": round(float(cv_rmse), 6),
          "fold_std": round(float(fold_std), 6) if fold_std is not None else prev.get("fold_std"),
          "res_corr_vs_best_gbdt": (
              round(float(res_corr_vs_best_gbdt), 4)
              if res_corr_vs_best_gbdt is not None
              else prev.get("res_corr_vs_best_gbdt")
          ),
          "runtime_s": round(float(runtime_s), 2),
          "cycle": cycle,
          "elo": round(float(elo), 1) if elo is not None else prev.get("elo"),
          "elo_ci_lo": round(float(elo_ci_lo), 1) if elo_ci_lo is not None else prev.get("elo_ci_lo"),
          "elo_ci_hi": round(float(elo_ci_hi), 1) if elo_ci_hi is not None else prev.get("elo_ci_hi"),
          "win_rate_pct": round(float(win_rate_pct), 2) if win_rate_pct is not None else prev.get("win_rate_pct"),
          "ensemble_weight": (
              round(float(ensemble_weight), 5)
              if ensemble_weight is not None
              else prev.get("ensemble_weight")
          ),
          "is_pareto_diversity": prev.get("is_pareto_diversity", False),
          "is_pareto_stability": prev.get("is_pareto_stability", False),
      }
      models[model_name] = entry
      self._recompute_pareto_in_state(state)
      if log_event_msg:
        std_s = f" std={entry['fold_std']:.5f}" if entry["fold_std"] is not None else ""
        self._append_event(state, device, f"{model_name} ({family}): 10F CV={entry['cv_rmse']:.5f}{std_s}")

  def record_ga_generation(
      self,
      generation: int,
      best_fitness: float,
      best_cv_rmse: float | None = None,
      winning_mode: str | None = None,
      population_diversity: float | None = None,
      mode_counts: dict[str, int] | None = None,
      reset: bool = False,
  ) -> None:
    with self._locked() as state:
      evo = state.setdefault("evolution", {})
      hist = [] if reset else list(evo.get("ga_generations", []))
      hist.append({
          "generation": int(generation),
          "best_fitness": round(float(best_fitness), 6),
          "best_cv_rmse": round(float(best_cv_rmse), 6) if best_cv_rmse is not None else None,
          "winning_mode": winning_mode,
          "population_diversity": round(float(population_diversity), 5) if population_diversity is not None else None,
          "mode_counts": mode_counts or {},
      })
      evo["ga_generations"] = hist[-200:]

  def set_map_elites_grid(self, grid_payload: dict[str, Any]) -> None:
    with self._locked() as state:
      state.setdefault("evolution", {})["map_elites_grid"] = grid_payload
      self._append_event(
          state,
          "TPU v5e-1",
          f"Updated MAP-Elites grid (best CV={grid_payload.get('cv_rmse', 'n/a')})",
      )

  def record_es_generation(
      self,
      generation: int,
      fold: int | str,
      best_loss: float,
      best_rmse: float | None = None,
      mean_std_ratio: float | None = None,
      weights: dict[str, float] | None = None,
      radii: dict[str, float] | None = None,
      reset: bool = False,
  ) -> None:
    with self._locked() as state:
      evo = state.setdefault("evolution", {})
      es = evo.setdefault("es_tailguard", {"generations": [], "weights": {}, "radii": {}})
      gens = [] if reset else list(es.get("generations", []))
      gens.append({
          "generation": int(generation),
          "fold": fold,
          "best_loss": round(float(best_loss), 6),
          "best_rmse": round(float(best_rmse), 6) if best_rmse is not None else None,
          "mean_std_ratio": round(float(mean_std_ratio), 5) if mean_std_ratio is not None else None,
      })
      es["generations"] = gens[-200:]
      if weights is not None:
        es["weights"] = {k: round(float(v), 5) for k, v in weights.items()}
      if radii is not None:
        es["radii"] = {k: round(float(v), 5) for k, v in radii.items()}

  def set_es_summary(
      self,
      cv_rmse: float,
      weights: dict[str, float],
      radii: dict[str, float],
      generations: list[dict[str, Any]] | None = None,
  ) -> None:
    with self._locked() as state:
      evo = state.setdefault("evolution", {})
      es = evo.setdefault("es_tailguard", {"generations": [], "weights": {}, "radii": {}})
      es["cv_rmse"] = round(float(cv_rmse), 6)
      es["weights"] = {k: round(float(v), 5) for k, v in weights.items()}
      es["radii"] = {k: round(float(v), 5) for k, v in radii.items()}
      if generations is not None:
        es["generations"] = generations[-200:]
      self._append_event(state, "TPU v5e-1", f"Joint Tail-Guard ES finished: nested CV={cv_rmse:.5f}")

  def set_nsga2_front(self, front_points: list[dict[str, Any]]) -> None:
    with self._locked() as state:
      state.setdefault("evolution", {})["nsga2_front"] = front_points
      self._append_event(state, "TPU v5e-1", f"NSGA-II evolved {len(front_points)} non-dominated Pareto genomes")

  def set_elo_results(
      self,
      rankings: list[dict[str, Any]],
      n_duels: int,
      total_comparisons: int,
      top_duel_matrix: dict[str, Any] | None = None,
      ensemble_weights: dict[str, float] | None = None,
  ) -> None:
    with self._locked() as state:
      state["elo_arena"] = {
          "n_models": len(rankings),
          "n_duels": int(n_duels),
          "total_comparisons": int(total_comparisons),
          "rankings": rankings,
          "top_duel_matrix": top_duel_matrix or {"models": [], "win_pct": []},
      }
      models = state.setdefault("models", {})
      for r in rankings:
        m = r.get("model")
        if m in models:
          models[m]["elo"] = round(float(r["elo"]), 1)
          models[m]["elo_ci_lo"] = round(float(r["elo_ci_lo"]), 1) if r.get("elo_ci_lo") is not None else None
          models[m]["elo_ci_hi"] = round(float(r["elo_ci_hi"]), 1) if r.get("elo_ci_hi") is not None else None
          models[m]["win_rate_pct"] = round(float(r["win_rate_pct"]), 2) if r.get("win_rate_pct") is not None else None
      if ensemble_weights:
        for m, w in ensemble_weights.items():
          if m in models:
            models[m]["ensemble_weight"] = round(float(w), 5)
      self._recompute_pareto_in_state(state)
      if rankings:
        top = rankings[0]
        self._append_event(
            state,
            "ELO Arena",
            f"ELO #1: {top.get('model')} (ELO={top.get('elo')}, CV={top.get('cv_rmse')})",
        )

  def set_bandit_state(
      self,
      families: list[dict[str, Any]],
      history_entry: dict[str, Any] | None = None,
      algorithm: str = "ThompsonSampling+UCB",
  ) -> None:
    with self._locked() as state:
      b = state.setdefault("bandit", {"algorithm": algorithm, "families": [], "history": []})
      b["algorithm"] = algorithm
      b["families"] = families
      if history_entry is not None:
        hist = list(b.get("history", []))
        hist.append(history_entry)
        b["history"] = hist[-50:]

  def set_archaeology(self, payload: dict[str, Any]) -> None:
    with self._locked() as state:
      state["residual_archaeology"] = payload
      self._append_event(
          state,
          "Archaeology",
          f"Residual scan: adv_auc={payload.get('adv_auc')}, top1%_mse={payload.get('top1pct_mse_share')}%",
      )

  def record_submission(
      self,
      version: str,
      file_name: str,
      cv_rmse: float | None,
      public_lb: float | None,
      rank: int | None = None,
      timestamp_utc: str | None = None,
      notes: str = "",
  ) -> None:
    with self._locked() as state:
      subs = state.setdefault("kaggle_submissions", [])
      subs = [s for s in subs if s.get("version") != version and s.get("file_name") != file_name]
      subs.append({
          "version": version,
          "file_name": file_name,
          "cv_rmse": round(float(cv_rmse), 6) if cv_rmse is not None else None,
          "public_lb": round(float(public_lb), 5) if public_lb is not None else None,
          "rank": rank,
          "timestamp_utc": timestamp_utc or _utc_now(),
          "notes": notes,
      })
      # Sort chronologically if possible, preserving v1..v9 order
      subs.sort(key=lambda s: str(s.get("timestamp_utc", "")))
      state["kaggle_submissions"] = subs
      lbs = [float(s["public_lb"]) for s in subs if s.get("public_lb") is not None]
      if lbs:
        state["meta"]["best_lb_rmse"] = round(min(lbs), 5)
      self._append_event(state, "Kaggle", f"Logged {version} ({file_name}): LB={public_lb}, CV={cv_rmse}")
