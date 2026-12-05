---
name: hill-climb-ml-model
description: >-
  Operates in iterative ML researcher mode to systematically hill-climb toward
  the highest possible predictive performance using error-driven hypotheses,
  leakage-free CV, novel feature representations, diverse model architectures
  (GBDTs, tabular deep learning, two-stage/residual hybrids), greedy
  hill-climbing ensembles, and post-processing. Use when the user asks to
  maximize model accuracy, run iterative ML research experiments, or discover
  novel modeling combinations on CPU or GPU.
---

# Hill-Climb ML Model (Iterative Researcher Mode)

Run disciplined, multi-iteration ML research to push predictive performance as
far as the signal allows. Every iteration follows a strict scientific loop:
**Diagnose Errors → Form Hypothesis → Implement Cleanly → Validate on Locked CV
→ Keep or Revert → Log & Repeat**.

## Bundled Helper Scripts
- [scripts/cv_and_ledger.py](./scripts/cv_and_ledger.py) — Creates locked CV
  folds (`create_locked_folds`: stratified deciles for regression, stratified
  for classification, or `GroupKFold`) and provides `ExperimentLedger` with the
  dual-criterion `KEEP`/`REVERT` gate and CSV logging.
- [scripts/tabular_resnet_plr.py](./scripts/tabular_resnet_plr.py) — Reusable
  PyTorch **Tabular ResNet with Periodic/Fourier Numerical Embeddings (PLR)**
  (Gorishniy et al.) with automatic CUDA AMP mixed precision or CPU fallback.
- [scripts/ensemble_climb.py](./scripts/ensemble_climb.py) — CLI & library for
  **nested-CV validated Caruana Forward Greedy Hill-Climbing** and **SLSQP
  Convex Optimal Blending** over cached OOF `.npy` predictions.
- [scripts/elo_arena.py](./scripts/elo_arena.py) — **ELO-Style Model Duel
  Arena** running a full round-robin tournament of metric-exact head-to-head
  duels across all contenders, stackers, and ensembles to produce
  order-invariant Bradley-Terry ELO ratings, 95% bootstrap CIs, pairwise win
  matrices, and Arena Tiers.

## Core Scientific Guardrails

1. **Lock one validation scheme before Iteration 0**:
   - Use `create_locked_folds()` from `scripts/cv_and_ledger.py` and persist
     `/content/cv_folds.npy` so every iteration is scored on identical splits.
   - Keep the held-out test set **completely untouched** during all
     hill-climbing iterations; evaluate test **once** at the very end.
2. **Dual-criterion Keep / Revert gate**:
   - Promote an iteration to `KEEP` if:
     - *(Consistent gain)* overall CV improves by `> min_delta` AND improves on
       a majority of folds (`≥ 3/5`), **OR**
     - *(Strong variance-safe gain)* overall CV improves substantially
       (`> strong_delta`) without increasing fold std.
   - Revert failed experiments immediately, but **always log them** in
     `/content/hill_climb_log.csv` and `/content/hill_climb_notes.md`.
3. **Decoupled feature switches & atomic hypotheses**:
   - Never short-circuit later feature stages when an earlier feature stage is
     reverted—keep each feature block independently toggleable on top of the
     current champion.
   - On small-to-medium datasets (`n < 5,000`), prefer small, high-signal
     atomic feature groups (3–6 features per iteration) over dumping 25+
     collinear ratios at once, which can inflate tree variance.
4. **Zero data leakage (inner-OOF nesting)**:
   - Every target encoder, group price anchor, KNN-target feature, scaler,
     PCA/clusterer, and first-stage residual-hybrid model **must** be fit
     strictly inside each outer training fold—using an **inner 4-fold OOF**
     pass to populate training rows so trees never overfit in-fold targets.
   - Precompute and cache the champion fold feature matrices once before Phase
     3 so all diverse architectures train fast on identical leak-free splits.
5. **Hardware-aware execution (CPU & GPU)**:
   - Detect GPU (`nvidia-smi`, `torch.cuda.is_available()`) vs. CPU up front.
   - Use CUDA for XGBoost (`device="cuda"`), CatBoost (`task_type="GPU"`),
     `scripts/tabular_resnet_plr.py` (AMP), and `cuML`; saturate all CPU cores
     (`n_jobs=-1`) otherwise.

## Multi-Iteration Research Playbook

### Iteration 0: Baseline & Error Anatomy
1. Build a clean baseline on the locked CV folds and cache
   `/content/oof_predictions/oof_baseline.npy`.
2. Diagnose the top-5% worst OOF errors (target caps/boundaries, right-tail
   skew, non-normal sale/class regimes, geographic/temporal clusters) and write
   3–5 falsifiable hypotheses to `/content/hill_climb_notes.md`.

### Phase 1: Target, Loss & Regime Engineering
- Test metric-aligned target transforms (`log1p`, Yeo-Johnson/Box-Cox, rank
  transforms) with exact inverse transforms before scoring.
- Test robust/custom losses (Huber, Pseudo-Huber, Tweedie, L1, Focal).
- For censored/capped targets (e.g., hard reporting ceilings), test a
  **two-stage hybrid**: Stage 1 classifier predicts `P(at_cap)` out-of-fold;
  Stage 2 regressor models uncapped values or uses `P(at_cap)` as a feature.

### Phase 2: High-Leverage & Novel Feature Research
Test one focused hypothesis per iteration and keep only CV winners:
- **Semantic NA & domain ordinal encodings** (structural absence vs. missing,
  group-median imputation strictly inside folds, explicit ordered scales).
- **Compact domain ratios, ages & quality×area interactions** + cyclical dates.
- **Coordinate rotations (`15°/30°/45°/60°`)** for geospatial/axis-aligned trees.
- **Inner-OOF smoothed target encoding** & group rate anchors.
- **Novel fold-safe multi-k KNN target & local density features** (`k=5, 15, 40`).
- **Unsupervised manifold & anomaly features** (PCA, K-Means/GMM distances,
  Isolation Forest scores).
- **Feature pruning pass**: drop bottom gain/null-importance noise features.

### Phase 3: Genuine Model Architecture Diversity
Cache `oof_<model>.npy` and `test_<model>.npy` under `/content/oof_predictions/`
for every distinct inductive bias:
1. **Multi-seed GBDTs**: `LightGBM` (GBDT + `extra_trees=True`), `XGBoost`
   (`depthwise` + `lossguide`), `HistGradientBoosting`, and `CatBoost` (if
   installed).
2. **Regularized Linear & Kernel Family**: Fold-safe `PowerTransformer` +
   `RobustScaler` + `OneHotEncoder` feeding `Ridge`, `ElasticNet`,
   `HuberRegressor`, and `SVR` (RBF kernel)—often delivers massive ensemble
   diversity with trees!
3. **Novel Tabular Deep Learning**: Import `fit_predict_fold` from
   [scripts/tabular_resnet_plr.py](./scripts/tabular_resnet_plr.py) to train
   the PyTorch Tabular ResNet with Periodic/Fourier Numerical Embeddings.
4. **Novel Residual-Boosted Hybrid**: Fit a smooth global linear/Huber model
   inside each fold (using inner-OOF predictions for training rows), then train
   a regularized shallow GBDT strictly on its residuals.

### Phase 4–5: Nested-CV Hill-Climbing Ensembling, ELO Model Duel Arena & Post-Processing
1. **Nested-CV Ensembling & Stacking** (prevents meta-overfitting):
   - Sanity-filter any diverged experimental contenders (e.g., uncalibrated
     DART runs) before feeding Level-2 stackers.
   - Run [scripts/ensemble_climb.py](./scripts/ensemble_climb.py) to compare
     **Caruana Forward Greedy Hill-Climbing** vs. **SLSQP Convex Optimal Blend**
     strictly via nested CV across all cached OOF models.
   - Also pit Level-2 stackers (`Ridge`, `Huber`, `BayesianRidge`) and a
     **Regime-Gated Specialist Ensemble** (separate smoothly gated blend weights
     for low/mid vs. high target regimes, fit inside nested CV).
2. **ELO-Style Model Duel Arena** (floats the true champion):
   - Run [scripts/elo_arena.py](./scripts/elo_arena.py) across every contender,
     hybrid, stacker, and ensemble (200–300 head-to-head metric-exact duels per
     pair) to produce Bradley-Terry ELO ratings with 95% bootstrap CIs,
     pairwise win probability matrices, and price/target-regime breakdowns.
3. **Nested-CV Post-Processing**:
   Test linear slope/bias recalibration, valid domain bound clipping, or
   isotonic/threshold tuning strictly via nested OOF CV—keep only if nested
   OOF CV improves.
4. **Single Final Holdout Evaluation**:
   Evaluate the #1 ELO Grand Champion once on the untouched holdout test set
   and compare final OOF CV vs. Test to verify zero overfitting.

## Researcher Visualizations in the Notebook

Append and run publication-ready cells at the end of the open Colab notebook
(`plt.style.use('tableau-colorblind10')`,
`plt.rcParams['text.parse_math'] = False`, takeaway titles, labeled axes with
units & thousands separators, font sizes `>= 12`, hidden top/right spines,
saved at `dpi=200` to `/content/figures/`, and **visually inspected** via
`read_file` before replying):

1. **Experiment Ledger & ELO Leaderboard Tables**: Formatted
   `/content/hill_climb_log.csv` + `/content/elo_arena_leaderboard.csv` +
   untouched holdout comparison.
2. **Chart 1 — Hill-Climbing Trajectory**
   (`/content/figures/hill_climb_trajectory.png`): Monotonic `KEEP` step
   envelope vs. `REVERT` attempts, annotated breakthroughs, and dashed final
   untouched test score line.
3. **Chart 2 — ELO Model Duel Arena Leaderboard & 95% CI**
   (`/content/figures/elo_arena_leaderboard.png`): Horizontal Bradley-Terry ELO
   ranking with 95% bootstrap CI error bars, colored by architecture family,
   showing win rate % and OOF score as the Grand Champion floats to #1.
4. **Chart 3 — Head-to-Head Model Duel Matrix & Regime Mastery**
   (`/content/figures/elo_arena_duels.png`): Pairwise win-rate heatmap
   `P(Row beats Col)` across top Arena finalists + performance by target regime.
5. **Chart 4 — Model Diversity & Ensemble Lift**
   (`/content/figures/hill_climb_ensemble.png`): OOF residual correlation
   heatmap + multi-family ensemble weights & lift over best single model.
6. **Chart 5 — Baseline → Best Single → Grand Champion Diagnostics**
   (`/content/figures/hill_climb_diagnostics.png`): Actual vs. predicted fit,
   error compression across target deciles, and absolute error distribution.

## Verification Checklist
1. Confirm `/content/hill_climb_log.csv`, `/content/hill_climb_notes.md`,
   `/content/oof_predictions/`, and `/content/champion_pipeline.joblib` exist
   with zero NaNs.
2. Confirm the untouched test set was evaluated once at the end and aligns with
   nested OOF CV.
3. Confirm every appended notebook cell ran green and visually inspect all
   three PNG charts under `/content/figures/`.
4. Summarize the baseline → champion progression, key `KEEP` vs. `REVERT`
   discoveries, final ensemble recipe, and clickable paths to all artifacts.
