#!/usr/bin/env python3
"""Persistent Meta-Experience Memory for the Self-Evolving ML Scientist loop.

Tracks every research round, paradigm family, honest CV score, optional live
leaderboard (LB) feedback, CV-to-LB transfer gap, and learned rules so each
evolutionary cycle allocates compute to high-ROI paradigm mutations.
"""

import json
import time
from pathlib import Path


class MetaExperienceMemory:
  """Append-only structured memory tracking paradigm ROI and CV-to-LB transfer."""

  def __init__(self, path: str | Path = "/content/meta_experience_memory.json"):
    self.path = Path(path)
    if self.path.exists():
      self.data = json.loads(self.path.read_text(encoding="utf-8"))
    else:
      self.data = {
          "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
          "rounds": [],
          "paradigm_registry": {},
          "learned_rules": [],
          "lb_history": [],
      }

  def save(self):
    self.path.parent.mkdir(parents=True, exist_ok=True)
    self.path.write_text(json.dumps(self.data, indent=2), encoding="utf-8")

  def record_round(
      self,
      round_id: int,
      hypothesis: str,
      paradigms_tested: list[dict],
      champion_name: str,
      champion_cv: float,
      prev_best_cv: float | None = None,
      diagnostics: dict | None = None,
  ) -> dict:
    gain = (prev_best_cv - champion_cv) if prev_best_cv is not None else 0.0
    entry = {
        "round_id": int(round_id),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hypothesis": hypothesis,
        "champion_name": champion_name,
        "champion_cv": round(float(champion_cv), 6),
        "cv_gain": round(float(gain), 6),
        "n_paradigms_tested": len(paradigms_tested),
        "paradigms_tested": paradigms_tested,
        "diagnostics": diagnostics or {},
    }
    self.data["rounds"].append(entry)

    for p in paradigms_tested:
      fam = p.get("paradigm_family", "unknown")
      reg = self.data["paradigm_registry"].setdefault(fam, {"runs": 0, "best_cv": 1e9, "total_marginal_lift": 0.0})
      reg["runs"] += 1
      reg["best_cv"] = min(reg["best_cv"], float(p.get("cv_score", 1e9)))
      reg["total_marginal_lift"] += float(p.get("marginal_lift", 0.0))

    self.save()
    return entry

  def record_lb_feedback(
      self,
      submission_name: str,
      cv_score: float,
      lb_score: float,
      rank: int | None = None,
      total_teams: int | None = None,
      notes: str = "",
  ):
    entry = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "submission": submission_name,
        "cv_score": round(float(cv_score), 6),
        "lb_score": round(float(lb_score), 6),
        "cv_lb_gap": round(float(lb_score - cv_score), 6),
        "rank": rank,
        "total_teams": total_teams,
        "notes": notes,
    }
    self.data["lb_history"].append(entry)
    self.save()
    return entry

  def add_learned_rule(self, rule: str, evidence: str):
    if not any(r["rule"] == rule for r in self.data["learned_rules"]):
      self.data["learned_rules"].append({
          "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
          "rule": rule,
          "evidence": evidence,
      })
      self.save()

  def top_paradigm_families(self) -> list[tuple[str, dict]]:
    return sorted(
        self.data["paradigm_registry"].items(),
        key=lambda kv: (-kv[1]["total_marginal_lift"], kv[1]["best_cv"]),
    )
