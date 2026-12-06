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
     - *Foundation, LLM Semantic & Graph/Retrieval Views (`L4 22 GB`)*: `TabPFN v2`
       zero-shot prior inference, LLM housing dossiers (`Qwen2.5-3B + BGE-large`,
       `DeBERTa-v3`), and tabular relational architectures (`GATv2` comparable-sales
       graph, `RealTabR` retrieval-augmented kNN, `Switch-MoE`, grouped `FT-Transformer`).
     - *Conformal Uncertainty-Weighted Semi-Supervised Distillation*: train a
       teacher committee (`CatBoost + FoldClean Ridge + FoldClean ElasticNet`)
       purely inside each training fold, keep confident unlabeled test rows
       below an agreement uncertainty quantile (`<= Q72`, inside bounded size
       domain), and retrain the student weighted by Gaussian kernel confidence.
3. **Axis 3: Loss, Robustness & Bagging Geometry**
   - Squared (`L2`), **Centered Huber / PseudoHuber** (`y - y_mean`,
     `base_score=0.0`), **Tukey Trimean Quantile Regression** (`0.25*Q25 +
     0.50*Q50 + 0.25*Q75` for heavy-tailed asymmetric residuals), and **Single-Split
     Locked 10-Fold Evaluation (`folds_10`)** paired with in-fold multi-seed
     bagging to crush variance without masking split instability under `3x10`
     averaging.
   - **Soft Leverage Downweighting** (`sample_weight`, e.g., Cauchy-IRLS) for
     linear/kernel models vs. **Unfiltered All-Rows Training** for bounded tree
     models so the ensemble captures both clean slopes and extreme regimes.
4. **Axis 4: Bidirectional Cross-Modal Hybrids & Pillar-Hierarchical Meta-Swarms**
   - **Forward Residual Hybrid (`Linear/Kernel -> Tree`)**: inner-OOF Huber or
     ElasticNet draws the global hyperplane; shallow CatBoost/LightGBM boosts
     local nonlinear residuals.
   - **Reverse Residual Smoother (`Tree -> Linear/Kernel`)**: inner-OOF
     CatBoost/XGBoost captures sharp regime splits and anomalies; Ridge/SVR
     smooths out tree-staircase residuals.
   - **Stage-2 Cross-Modal Hybrids (strictly inner-5-fold OOF)**: stack inner-fold
     Stage-1 predictions across disparate paradigms (`TabPFN v2 -> CatBoost`,
     `Smooth Spline -> TabPFN v2`, `CatBoost -> TabPFN v2`) with zero outer-fold
     leakage.
   - **Multi-Objective, QD & Pillar-Hierarchical Meta-Evolution**: Strictly
     inner-fold forward pruning into an orthogonal elite pool followed by
     nested-CV `GA Regime-Gated Dual`, `2D MAP-Elites QD` (entropy vs. tree-smooth
     balance niches), `NSGA-II` Pareto optimization `(RMSE, Fold-Std, Tail Huber)`,
     `Joint Tail-Guard ES`, **Decorrelated Gibbs Dirichlet BMA**, and
     **Pillar-Hierarchical BMA** across orthogonal model pillars (`Linear/Kernel`,
     `GBDT/TPU-Neural`, `Foundation/LLM`, `Graph/Retrieval/MoE`, `Cross-Modal Hybrids`).

## Hardware Selection & Cost-Routing Matrix

Route workloads by measured compute-unit (`CU/hr`) crossover rather than blindly pinning everything to a GPU:

| Tier & Rate (`$0.10/CU`) | Best-Fit Workloads | Measured Cost & Speed vs 8-vCPU EPYC (`0.26 CU/hr`) | Avoid Routing Here |
| :--- | :--- | :--- | :--- |
| **CPU High-RAM** (`AMD EPYC 7B12`, 8 vCPU, `0.26 CU/hr`) | Small/medium GBDTs (`<25k` rows: XGBoost, CatBoost, LightGBM), small-batch PyTorch (`bs<=64`), lightweight QD (`MAP-Elites` `0.39 mCU`) | `4x GBDT`: `161.49s` (`11.66 mCU`, `7.2x-9.9x` cheaper than T4/L4); `4-Model JAX Swarm`: `458.90s` (`33.14 mCU`); `Spectral-ARD`: `180.94s` | Dense `O(N^3)` Cholesky solves (`180.94s`) and large batched neural ensembles (`TabM-16H`: `238.28s`) |
| **GPU T4** (`Tesla T4`, 14.56 GB VRAM, `1.32 CU/hr`) | Cost-optimal vectorized JAX neural ensembles (`TabM-16H`, `NODE`), full 4-model JAX swarms, single-shot/low-fold runs | `4-Model JAX Swarm`: `64.76s` (`23.74 mCU` — `28%` cheaper & `7.1x` faster vs CPU); `4x GBDT`: `229.89s` (`84.29 mCU`) | `CatBoost` `<25k` rows (`129.85s`/`62.81s` CUDA build overhead is `1.7x-4.3x` slower & `9x-22x` pricier than CPU) |
| **GPU L4** (`22.03 GB` VRAM, `2.73 CU/hr`) | `22 GB` VRAM workloads: `TabPFN v2`, LLM dossiers (`Qwen2.5-3B + BGE-large`, `DeBERTa-v3`), `GATv2`/`RealTabR`/`Switch-MoE`/`FT-Transformer`, Stage-2 Cross-Modal Hybrids, latency-sensitive wide `XGBoost` (`16.72s`) | `4-Model JAX Swarm`: `55.16s` (`41.83 mCU`); `4x GBDT`: `151.47s` (`114.87 mCU`); `3.76x` on wide 558-col `XGBoost`; `5.91x` on `JAX NODE`; `28.95x` on `Spectral-ARD` | Cost-sensitive JAX swarms (`41.83 mCU` trails T4 `23.74` and TPU `33.80`) and `CatBoost` `<25k` rows |
| **TPU v5e-1** + bundled `24-vCPU EPYC 7B13` (`3.43 CU/hr`) | Amortized multi-fold / evolutionary JAX swarms, dense `O(N^3)` Cholesky (`Spectral-ARD`), concurrent host CPU GBDT+spline pipelines | `Spectral-ARD`: `1.66s` warm (`1.59 mCU`, `108.8x` faster & `8.2x` cheaper vs CPU `180.94s`); `4-Model JAX Swarm`: `35.48s` (`33.80 mCU`, `12.9x` faster vs CPU); concurrent `24-vCPU` host runs CatBoost/Splines at zero extra CU burn | Single-shot tiny runs with heavy XLA cold compile (`+30.50s` on `Spectral-ARD`) and pure GBDT-only scripts that leave the TPU chip idle |

Always saturate the bundled 24-vCPU `AMD EPYC 7B13` host alongside TPU JAX swarms (running CatBoost, XGBoost, and `scipy` splines in worker processes while XLA executes on the TPU core).

## Self-Reinforcing Execution Rules

1. **Zero outer-fold leakage & `folds_10` lock**: Lock one canonical `folds_10`
   split across all compute backends and stages; never average `3x10` repeats
   to mask split variance during model selection, and ban synthetic partial-sale
   flags (such as `IsPartialBig`) that memorize training anomalies. Enforce
   strictly inner-fold target encoding, DAE, semi-supervised teachers,
   forward model pruning, `soft_tail_guard` radius tuning, and Stage-1
   cross-modal OOF inputs. Fixed-shape padding (`d_max`, `n_tr_max`) + sample
   weight masking avoids multi-shape XLA recompilations.
2. **Dual `All1460` / `Norm1458` telemetry**: Track both all-rows CV
   (`All1460`, capturing full regime + tail behavior) and normal-body CV
   (`Norm1458`, isolating the 1,458 non-outlier body) on every model and ensemble
   so neither tail chasing nor body drift hides behind a single aggregate score.
3. **Decoupled Tail-Guarding & Pillar Balance Over Single-Hybrid Concentration**:
   Wrap unbounded clean-slope or elasticity linear, kernel, and neural models
   individually with `tune_soft_tail_guard_oof()` anchored to seed-bagged
   oblivious trees, or jointly optimize weights + `tanh` radii via
   `run_joint_tailguard_es_nested_cv()`. Preserve multi-pillar mass rather than
   over-weighting a single cross-modal hybrid (`48.1%` cross-modal weight in
   `C8_PillarHierBMA_a20` regressed LB `+32 bps` vs balanced `Meta_Dirichlet_BMA`
   and `C8_TriPillar_All1460_Apex`).
4. **Pre-submission Variance-Ratio & Calibration Gate**: Run `oof_diagnostics.py`
   before every holdout test or competition submission. Reject or re-balance any
   candidate with **`std_ratio > 1.005`** (`std(test_pred) / std(y_train)`, which
   flagged `Hybrid_TabPFN_to_CB` at `1.0165`), clipping pileups, or uncontrolled
   tail extrapolation unless tail-guarded and bridged with bounded tree
   paradigms.
5. **Budget Live Submissions Scientifically**: Only submit when a new paradigm
   delivers a verified honest `All1460` / `Norm1458` CV improvement AND passes
   `std_ratio <= 1.005` calibration diagnostics. Record every CV-vs-LB delta in
   `MetaExperienceMemory` and promote verified lessons back into `SKILL.md` and
   helper scripts.
6. **Async GitHub Issue Triage & Live Swarm Monitor Loop**: While L4, TPU, and
   CPU swarms execute concurrently, record live metrics atomically with
   `LiveSwarmTracker`, rebuild interactive Pareto/ELO/QD views into `docs/`, and
   push milestones cleanly to GitHub Pages.
