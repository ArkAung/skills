---
name: self-evolving-ml-scientist
description: >-
  Operates a closed-loop, self-reinforcing, self-improving ML scientist engine
  that mines its own residual blind spots via Residual Archaeology & Adversarial
  Validation, spawns genuinely orthogonal modeling paradigms across 4 axes
  (Target Decomposition, Multi-View Feature Geometry, Loss/Robustness Geometry,
  and Forward/Reverse Cross-Paradigm Hybrids), co-evolves non-negative convex
  and Genetic-Algorithm meta-architectures in a Bradley-Terry ELO Arena, audits
  CV-to-test calibration before every submission, and persists paradigm ROI and
  learned rules into Meta-Experience Memory across cycles. Use when the user
  asks for an autonomous self-improving ML research loop, breakthrough tabular
  performance, or iterative Kaggle leaderboard climbing.
---

# Self-Evolving ML Scientist (Closed-Loop Paradigm Discovery & Co-Evolution)

Act as an evolving ML research scientist rather than a static AutoML script.
Each cycle closes the loop between **error geometry, paradigm creation,
co-evolutionary selection, live feedback, and persistent skill memory**:

```
Diagnose (Residual Archaeology + Adversarial Shift Scan)
  -> Spawn Orthogonal Paradigms (Target x Feature View x Loss x Hybrid Axis)
  -> Co-Evolve Meta-Architectures & Duel in Bradley-Terry ELO Arena
  -> Audit CV-to-Test Calibration & Extrapolation (oof_diagnostics.py)
  -> Evaluate / Submit & Record CV-vs-LB Delta into Meta-Experience Memory
  -> Prune Low-Transfer Traps, Reinforce High-ROI Paradigms & Repeat
```

## Bundled Helper Scripts
- [scripts/meta_memory.py](./scripts/meta_memory.py) — Persistent
  `MetaExperienceMemory` (`experience_memory.json`) recording round hypotheses,
  paradigm family ROI, marginal ensemble lift, live CV-vs-LB feedback deltas,
  and promoted engineering rules.
- [scripts/residual_archaeology.py](./scripts/residual_archaeology.py) —
  Automated `adversarial_validation_scan()` (train-vs-test ROC-AUC + density
  ratio weights) and `mine_residual_pockets()` (shallow residual decision tree,
  squared-error tail concentration, categorical regime hotspots, decile error
  profiles, and automated Paradigm Spawn Proposals).
- [scripts/paradigm_spawner.py](./scripts/paradigm_spawner.py) — Four-axis
  spawning primitives: `compute_cauchy_irls_weights()` (soft leverage
  downweighting without row deletion), `TargetRatioDecomposer()` (`log(y /
  size_driver)` decomposition), `compute_group_relative_features()`,
  `inner_oof_multi_target_encode()`, `soft_tail_guard()`, and
  `tune_soft_tail_guard_oof()` (in-fold `tanh` anchor radius tuning capping
  unbounded clean-slope linear/kernel/neural tails onto bounded tree anchors).
- [scripts/meta_coevolution.py](./scripts/meta_coevolution.py) — Full Round-2/3
  co-evolution engine (`run_coevolution_round`) pitting strictly nested-CV
  `SLSQP Convex`, `SLSQP L2-Shrunk`, `Caruana Greedy`, `Huber Convex Simplex`,
  `GA Regime-Gated Dual`, `GA Uncertainty-Gated`, `GA Open Multi-Paradigm`, and
  `Apex Co-Evolved Super-Ensemble` in the Bradley-Terry ELO Arena, plus
  majority-fold nested-CV `nested_cv_calibrate()` and two-hinge
  `nested_cv_piecewise_tail_calibrate()` gates.
- [scripts/tpu_swarm_scientist.py](./scripts/tpu_swarm_scientist.py) —
  JAX-TPU vectorized swarm engine (`fit_predict_tabm_plr_swarm` 16-head
  BatchEnsemble Periodic-PLR ResNet, `fit_predict_neural_oblivious_forest`
  NODE-style differentiable oblivious forest, `fit_predict_tabr_retrieval`
  self-masked retrieval attention network, `fit_predict_diff_loo_ard_kernel`
  exact analytical LOO-CV multi-kernel ARD machine, `run_map_elites_meta_swarm`
  2D Quality-Diversity evolutionary blender, and `ThompsonBanditParadigmAllocator`).

Composes seamlessly with `hill-climb-ml-model` scripts (`cv_and_ledger.py`,
`tabular_resnet_plr.py`, `ensemble_climb.py`, `genetic_breed.py`,
`elo_arena.py`, and `oof_diagnostics.py`).

## Four Orthogonal Axes of Paradigm Spawning

Never burn compute making 10 tiny copies of the same tree. Whenever Residual
Archaeology exposes a failure pocket, spawn candidates across **different
mathematical axes**:

1. **Axis 1: Target Geometry Decomposition**
   - Standard `log1p(y)` vs. **Multiplicative Ratio Decomposition**
     (`log(y / EffectiveSizeDriver)` -> reconstruct `log(EffectiveSizeDriver) +
     f(X)`). Factoring out the dominant scale driver cuts target variance by
     30–50% and lets trees focus every split on quality, location, and
     condition multipliers while generalizing smoothly to out-of-range sizes.
   - Compare optimal Box-Cox `lambda` vs. `log1p` strictly inside nested CV.
2. **Axis 2: Multi-View Feature Geometry**
   - **Within-Group Relative Context (X-only, zero leakage)**: ratio and
     z-score of size, quality, and age relative to neighborhood/group medians.
   - **Architecture-Specific Feature Views**:
     - *Tree Native View*: raw ordinals + domain ratios + group-relative
       geometry + inner-OOF multi-stat target encoding (`mean`, `median`, `std`
       of both `log(y)` and `log(y / EffectiveSize)`).
     - *Smooth Spline / Polynomial View (Linear & Kernel)*: `boxcox1p(0.15)` +
       `IQR > 1e-6` scaling + `SplineTransformer` / degree-2 key interactions +
       full OHE (no aggressive `min_frequency` dropping rare signals).
     - *Periodic Neural View*: `PyTorch Tabular ResNet-PLR` (Fourier embeddings)
       with strictly inner-train validation checkpointing.
     - *Native-CTR Oblivious Tree View*: `CatBoost` on native categoricals with
       `max_ctr_complexity=2` to unlock ordered pair interactions on CPU without
       4-way CTR slowdown.
3. **Axis 3: Loss, Robustness & Bagging Geometry**
   - Squared (`L2`), **Centered Huber / PseudoHuber** (`y - y_mean`,
     `base_score=0.0`), **Tukey Trimean Quantile Regression** (`0.25*Q25 +
     0.50*Q50 + 0.25*Q75` for heavy-tailed asymmetric residuals), and **Repeated
     Multi-Seed Stratified K-Fold Bagging** (e.g., 3x10-fold = 30 models) to
     cut fold-split variance on small-to-medium datasets.
   - **Soft Leverage Downweighting** (`sample_weight`) for linear/kernel models
     vs. **Unfiltered All-Rows Training** for bounded tree models so the
     ensemble captures both clean global slopes and extreme sub-populations.
4. **Axis 4: Bidirectional Cross-Paradigm Hybrids**
   - **Forward Residual Hybrid (`Linear/Kernel -> Tree`)**: inner-OOF Huber or
     ElasticNet draws the global hyperplane; shallow CatBoost/LightGBM boosts
     local nonlinear residuals.
   - **Reverse Residual Smoother (`Tree -> Linear/Kernel`)**: inner-OOF
     CatBoost/XGBoost captures sharp regime splits and anomalies; Ridge/SVR
     smooths out tree-staircase residuals.

## Self-Reinforcing Execution Rules

1. **Zero outer-fold leakage**: No outer-val `eval_set=(Xva, y_va)` early
   stopping for Level-2 stacker inputs; no external data that leaks competition
   test answers; strict inner-OOF nesting for every target encoder and Stage-1
   hybrid.
2. **Decoupled Tail-Guarding & Cross-Axis Synthesis Over Monolithic Blends**:
   When dropping extreme anomalies strictly inside training folds produces
   strong interior linear, kernel, or neural models (`FoldClean_*`) that blow up
   on out-of-range test rows, decouple each architecture (`Lasso`, `ElasticNet`,
   `SVR`, `KernelRidge`, `ResNet-PLR`) and wrap it individually with
   `tune_soft_tail_guard_oof()` anchored to seed-bagged oblivious trees. Cross
   axes by combining `TargetRatioDecomposer` (`log(y / EffectiveSF)`) with
   tail-guarded clean-slope splines (`PPSF_FoldClean_Guard_SplineLassoSVR` hit
   `0.11056` All-1,460 CV alone, lifting `Caruana Greedy` / `SLSQP Convex` to
   `0.10977` Honest CV with `0` `oof_diagnostics` warnings and consistent live
   Kaggle gains from `0.11959 -> 0.11923 -> 0.11895 -> 0.11884`). Keep
   majority-fold CV gates on post-hoc calibration (`nested_cv_calibrate`,
   `nested_cv_piecewise_tail_calibrate`) and automatically revert if
   `< majority` of folds improve. Where an All-Rows pipeline and a Clean-Slope
   pipeline maintain large irreducible test-row disagreement on anomalous
   sub-populations (e.g., `Edwards + GrLivArea > 4000` partial sales, `RMSD >
   0.02`), check a strictly calibrated convex cross-pipeline bridge (`0.68 *
   all_rows_elo1 + 0.32 * clean_portfolio`), which hedged tail ambiguity and
   cut live Kaggle error from `0.11884 -> 0.11823` (Top `7.06%` legitimate).
3. **Pre-submission Calibration Gate**: Run `oof_diagnostics.py` before every
   holdout test or competition submission. Reject any candidate showing
   variance inflation (`std(test_pred) > std(y_train)`), clipping pileups, or
   uncontrolled tail extrapolation unless tail-guarded or bridged with bounded
   tree paradigms.
4. **Budget Live Submissions Scientifically**: Only submit when a new paradigm
   delivers a verified honest All-Rows Nested-CV improvement AND passes
   calibration diagnostics. Record every CV-vs-LB delta in `MetaExperienceMemory`
   and promote verified lessons back into `SKILL.md` and helper scripts.
5. **Async GitHub Issue Triage & Live Research Log Loop**: While long training
   or CV jobs run in the background, check open GitHub issues (`gh issue list
   --state open`) on the skills/project repository, address requested skill
   fixes, visuals, or blog rewrites, rebuild `/docs`, commit cleanly, `git push`
   so GitHub Pages stays continuously synchronized (never leave placeholder
   comments on disk), and close resolved issues with commit references.
