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
  JAX-TPU vectorized swarm engine (`fit_predict_tabm_plr_swarm` 16/32-head
  BatchEnsemble Periodic-PLR ResNet, `fit_predict_neural_oblivious_forest`
  NODE-style differentiable oblivious forest, `fit_predict_tabr_retrieval`,
  `fit_predict_diff_loo_ard_kernel`, `fit_predict_spectral_ard_loo_kernel`
  composite Matern-3/2+RBF+Quad/Lin ARD LOO-CV + IRLS,
  `fit_predict_dae_tabm_semisup` X-only swap-noise denoising autoencoder + TabM,
  `fit_predict_nam_pairwise_attn` additive Fourier + low-rank bilinear
  interactions, `fit_predict_pocket_moe_tpu` load-balanced mixture of experts,
  `run_map_elites_meta_swarm` 2D QD archive, `run_joint_tailguard_es_nested_cv`
  joint simplex + tail-guard radii CEM/ES, `run_nsga2_pareto_nested_cv`, and
  `ThompsonBanditParadigmAllocator`).
- [scripts/live_telemetry.py](./scripts/live_telemetry.py) — Process-safe
  (`fcntl.flock` + atomic temp-file swap) `LiveSwarmTracker` publishing live
  model metrics, 2D Pareto frontiers (accuracy vs. diversity and accuracy vs.
  fold stability), ELO rankings, duel matrices, MAP-Elites grids, Joint ES
  radii/weights, Bandit posteriors, Residual Archaeology, and Kaggle climbs to
  `live_status.json` for static dashboard sync.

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
   - **Elasticity Residual Decomposition** (`y - beta * log1p(EffectiveSF)`,
     estimating `beta ~ 0.705` strictly inside each training fold via Huber
     regression).
   - Compare optimal Box-Cox `lambda` vs. `log1p` strictly inside nested CV.
2. **Axis 2: Multi-View Feature Geometry & Semi-Supervised Representation**
   - **Within-Group Relative Context (X-only, zero leakage)**: ratio and
     z-score of size, quality, and age relative to neighborhood/group medians.
   - **Architecture-Specific Feature Views**:
     - *Tree Native View*: raw ordinals + domain ratios + group-relative
       geometry + inner-OOF multi-stat target encoding (`mean`, `median`, `std`
       of both `log(y)` and `log(y / EffectiveSize)`).
     - *Smooth Spline / Polynomial View (Linear & Kernel)*: `boxcox1p(0.15)` +
       `IQR > 1e-6` scaling + `SplineTransformer` / degree-2 key interactions +
       full OHE (no aggressive `min_frequency` dropping rare signals).
     - *Periodic Neural & Oblivious Neural Views (TPU)*: `TabM-PLR`
       (BatchEnsemble Fourier embeddings), `NODE` differentiable oblivious
       trees (`128` trees, depth `5`), `NAM` Fourier + low-rank pairwise
       interactions, `PocketMoE` gated experts, and swap-noise `DAE` latent
       representations trained on all unlabeled `X` rows (`train + test`).
     - *Native-CTR Oblivious Tree View*: `CatBoost` on native categoricals with
       `max_ctr_complexity=2` to unlock ordered pair interactions on CPU without
       4-way CTR slowdown.
     - *Conformal Uncertainty-Weighted Semi-Supervised Distillation*: train a
       teacher committee (`CatBoost + FoldClean Ridge + FoldClean ElasticNet`)
       purely inside each training fold, keep confident unlabeled test rows
       below an agreement uncertainty quantile (`<= Q72`, inside bounded size
       domain), and retrain the student weighted by Gaussian kernel confidence.
3. **Axis 3: Loss, Robustness & Bagging Geometry**
   - Squared (`L2`), **Centered Huber / PseudoHuber** (`y - y_mean`,
     `base_score=0.0`), **Tukey Trimean Quantile Regression** (`0.25*Q25 +
     0.50*Q50 + 0.25*Q75` for heavy-tailed asymmetric residuals), and **Repeated
     Multi-Seed Stratified K-Fold Bagging** (`3x10-fold = 30 folds`) across
     CPU (`Guard_3x10_Cauchy_SplineLasso`, `SemiSup_3x10_CatBoost`) and TPU
     (`TPU_NODE_3x10_Swarm`, `TPU_TabM_32H_3x10`) to crush split variance.
   - **Soft Leverage Downweighting** (`sample_weight`, e.g., Cauchy-IRLS) for
     linear/kernel models vs. **Unfiltered All-Rows Training** for bounded tree
     models so the ensemble captures both clean slopes and extreme regimes.
4. **Axis 4: Bidirectional Cross-Paradigm Hybrids & Evolutionary Meta-Swarms**
   - **Forward Residual Hybrid (`Linear/Kernel -> Tree`)**: inner-OOF Huber or
     ElasticNet draws the global hyperplane; shallow CatBoost/LightGBM boosts
     local nonlinear residuals.
   - **Reverse Residual Smoother (`Tree -> Linear/Kernel`)**: inner-OOF
     CatBoost/XGBoost captures sharp regime splits and anomalies; Ridge/SVR
     smooths out tree-staircase residuals.
   - **Multi-Objective & QD Meta-Evolution**: Marginal forward pruning into an
     orthogonal elite pool followed by nested-CV `GA Regime-Gated Dual`,
     `2D MAP-Elites QD` (entropy vs. tree-smooth balance niches), `NSGA-II`
     Pareto optimization `(RMSE, Fold-Std, Tail Huber)`, and `Joint Tail-Guard
     ES` (co-evolving simplex weights and `soft_tail_guard` radii jointly).

## Hardware Selection & Cost-Routing Matrix

Route workloads by measured compute-unit (`CU/hr`) crossover rather than blindly pinning everything to a GPU:

| Tier & Rate (`$0.10/CU`) | Best-Fit Workloads | Measured Advantage vs 8-vCPU EPYC (`0.26 CU/hr`) | Avoid Routing Here |
| :--- | :--- | :--- | :--- |
| **CPU High-RAM** (`AMD EPYC 7B12`, 8 vCPU, `0.26 CU/hr`) | Small/medium GBDTs (`<25k` rows: XGBoost, CatBoost, LightGBM), small-batch PyTorch (`bs<=64`), lightweight QD (`MAP-Elites` `0.39 mCU`) | `7.2x-9.9x` lower CU cost on 4x GBDT suite (`11.66` vs `84.29 mCU` T4 / `114.87 mCU` L4); faster raw wall-clock on small/medium CatBoost & `bs=64` PyTorch DCNv2 | Dense `O(N^3)` Cholesky solves (`180.94s`) and large batched neural ensembles (`TabM-16H`: `238.28s`) |
| **GPU T4** (`Tesla T4`, 14.56 GB VRAM, `1.32 CU/hr`) | Cost-optimal vectorized JAX neural ensembles (`TabM-16H`, `NODE`), full 4-model JAX swarms, single-shot/low-fold runs where long XLA compile dominates | `28%` cheaper AND `7.1x` faster on 4-model JAX swarm (`23.74 mCU`, `64.76s` vs CPU `33.14 mCU`, `458.90s`); `1.31x` cheaper & `6.65x` faster on `TabM-16H` | `CatBoost` `<25k` rows (`129.85s`/`62.81s` CUDA build overhead is `1.7x-4.3x` slower AND `9x-22x` pricier than CPU) |
| **GPU L4** (`22.03 GB` VRAM, `2.73 CU/hr`) | Models exceeding T4's `14.56 GB` VRAM; latency-sensitive wide `XGBoost` (`16.72s`) and `JAX NODE` (`5.80s`) | `3.76x` on wide 558-col `XGBoost`; `5.91x` on `JAX NODE`; `28.95x` on `Spectral-ARD` | Cost-sensitive JAX swarms (`41.83 mCU` trails T4 `23.74` and TPU `33.80`) and `CatBoost` `<25k` rows |
| **TPU v5e-1** + bundled `24-vCPU EPYC 7B13` (`3.43 CU/hr`) | Amortized multi-fold / evolutionary JAX swarms, dense `O(N^3)` Cholesky (`Spectral-ARD`), concurrent host CPU GBDT+spline pipelines | `108.8x` faster & `8.24x` cheaper on `Spectral-ARD` (`1.66s`, `1.59 mCU` warm); `12.9x` faster 4-model JAX swarm (`35.48s`) at parity cost with CPU (`33.80 mCU`), plus free 24-vCPU host (`32.15s` CatBoost) | Single-shot tiny runs with heavy XLA cold compile (`+30.50s` on `Spectral-ARD`) and pure GBDT-only scripts that leave the TPU chip idle |

Always saturate the bundled 24-vCPU `AMD EPYC 7B13` host alongside TPU JAX swarms (running CatBoost, XGBoost, and `scipy` splines in worker processes while XLA executes on the TPU core).

## Self-Reinforcing Execution Rules

1. **Zero outer-fold leakage**: No outer-val `eval_set=(Xva, y_va)` early
   stopping for Level-2 stacker inputs; no external data that leaks competition
   test answers; strict inner-OOF nesting for every target encoder, DAE, semi-
   supervised teacher, and Stage-1 hybrid. Fixed-shape padding (`d_max`,
   `n_tr_max`) + sample weight masking avoids multi-shape XLA recompilations.
2. **Decoupled Tail-Guarding & Cross-Axis Synthesis Over Monolithic Blends**:
   Wrap unbounded clean-slope or elasticity linear, kernel, and neural models
   individually with `tune_soft_tail_guard_oof()` anchored to seed-bagged
   oblivious trees, or jointly optimize their weights + `tanh` radii via
   `run_joint_tailguard_es_nested_cv()`. Keep majority-fold nested-CV gates on
   post-hoc calibration (`nested_cv_calibrate`,
   `nested_cv_piecewise_tail_calibrate`).
3. **Pre-submission Calibration Gate**: Run `oof_diagnostics.py` before every
   holdout test or competition submission. Reject any candidate showing
   variance inflation (`std(test_pred) > std(y_train)`), clipping pileups, or
   uncontrolled tail extrapolation unless tail-guarded or bridged with bounded
   tree paradigms.
4. **Budget Live Submissions Scientifically**: Only submit when a new paradigm
   delivers a verified honest All-Rows Nested-CV improvement AND passes
   calibration diagnostics. Record every CV-vs-LB delta in `MetaExperienceMemory`
   and promote verified lessons back into `SKILL.md` and helper scripts.
5. **Async GitHub Issue Triage & Live Swarm Monitor Loop**: While TPU and CPU
   swarms execute concurrently, record live metrics atomically with
   `LiveSwarmTracker`, rebuild interactive Pareto/ELO/QD views into `docs/`, and
   push milestones cleanly to GitHub Pages.
