---
name: hill-climb-ml-model
description: >-
  Operates in iterative ML researcher mode to systematically hill-climb toward
  the highest possible predictive performance using error-driven hypotheses,
  leakage-free CV, novel feature representations, diverse model architectures
  (GBDTs, CatBoost, linear/kernel, PyTorch Tabular ResNet-PLR, residual
  hybrids), Genetic-Algorithm multi-paradigm model breeding, ELO-style model
  duel arenas, and live notebook visualizations. Use when the user asks to
  maximize model accuracy, run iterative ML research experiments, evolve novel
  model combinations, or duel models in an ELO arena on CPU or GPU.
---

# Hill-Climb ML Model (Iterative Researcher, Genetic Breeding & ELO Arena)

Run disciplined, multi-iteration ML research to push predictive performance to
the frontier. Every iteration follows a strict scientific loop:
**Diagnose Errors → Form Hypothesis → Implement Cleanly → Validate on Locked CV
→ Keep or Revert → Breed Novel Combos → Duel in ELO Arena → Visualize Live**.

## Bundled Helper Scripts
- [scripts/cv_and_ledger.py](./scripts/cv_and_ledger.py) — Creates locked CV
  folds (`create_locked_folds`: stratified deciles for regression, stratified
  for classification, or `GroupKFold`) and provides `ExperimentLedger` with the
  dual-criterion `KEEP`/`REVERT` gate and CSV logging.
- [scripts/tabular_resnet_plr.py](./scripts/tabular_resnet_plr.py) — Reusable
  PyTorch **Tabular ResNet with Periodic/Fourier Numerical Embeddings (PLR)**
  (Gorishniy et al.) with automatic CUDA AMP mixed precision or CPU fallback.
- [scripts/ensemble_climb.py](./scripts/ensemble_climb.py) — CLI & library for
  **nested-CV validated Caruana Forward Greedy Hill-Climbing**, **SLSQP Convex
  Optimal Blending**, and **L2-Shrunk Non-Negative Simplex Blending
  (`slsqp_l2`)** over cached OOF `.npy` predictions, with automatic diverged-model
  filtering (`healthy_model_mask`).
- [scripts/genetic_breed.py](./scripts/genetic_breed.py) — **Nested-CV
  Multi-Paradigm Genetic Algorithm Model-Combo Breeder** evolving 6 distinct
  combination paradigms (`Arithmetic`, `Power-Mean`, `Transform-Space Hybrid`,
  `Trimmed Consensus`, `Regime-Gated Dual`, and `Uncertainty-Gated
  Disagreement`) with optional `--huber-fitness` and automatic diverged-model
  guarding.
- [scripts/elo_arena.py](./scripts/elo_arena.py) — **Vectorized ELO-Style Model
  Duel Arena** (exact analytical-gradient Bradley-Terry MLE + 80-bootstrap 95%
  CIs) running 200–300 head-to-head metric-exact duels per pair across all
  models, hybrids, stackers, and evolved combos to float the true #1 champion.
- [scripts/oof_diagnostics.py](./scripts/oof_diagnostics.py) — **CV-to-Test
  Calibration, Extrapolation & Data-Integrity Auditor** (`audit_train_test_features`,
  `audit_predictions`) that catches test-only missing columns, out-of-range test
  typos, variance inflation (`std(test_pred) > std(y_train)`), diverged models,
  and linear-vs-tree tail extrapolation gaps without ever peeking at test labels.

## Core Scientific & Engineering Guardrails

1. **Lock one validation scheme before Iteration 0**:
   - Use `create_locked_folds()` from `scripts/cv_and_ledger.py` and persist
     `/content/cv_folds.npy` so every model and iteration is compared on
     identical splits.
   - Keep any held-out test set **completely untouched** during all
     hill-climbing, genetic evolution, and ELO duels; evaluate test **once** at
     the very end.
2. **Dual-criterion Keep / Revert gate**:
   - Promote an iteration to `KEEP` if:
     - *(Consistent gain)* overall CV improves by `> min_delta` AND improves on
       a majority of folds (`≥ 3/5`), **OR**
     - *(Strong variance-safe gain)* overall CV improves substantially
       (`> strong_delta`) without increasing fold std.
   - Revert failed experiments immediately, but **always log them** in
     `/content/hill_climb_log.csv` and `/content/hill_climb_notes.md`.
3. **Decoupled feature switches & atomic hypotheses**:
   - Never short-circuit later feature stages when an earlier stage is reverted;
     each feature block must be independently toggleable on top of the current
     champion.
   - On small-to-medium datasets (`n < 5,000`), test **atomic 3–6 feature
     blocks** per iteration instead of dumping 25+ collinear ratios at once.
4. **Zero data leakage (inner-OOF nesting)**:
   - Fit every target encoder, group anchor, KNN-target feature, scaler,
     PCA/clusterer, and first-stage residual-hybrid model strictly inside each
     outer training fold—using an **inner 4-fold OOF** pass to populate
     training rows so downstream trees never overfit in-fold targets.
   - Precompute and cache the champion fold feature matrices once before Round
     1 so 15+ diverse architectures train rapidly on identical leak-free splits.
5. **Battle-tested CPU / GPU speed, numerical stability & CV-to-LB generalization tricks**:
   - Detect GPU (`nvidia-smi`, `torch.cuda.is_available()`) vs. CPU up front.
     Use CUDA for XGBoost (`device="cuda"`), CatBoost (`task_type="GPU"`),
     `scripts/tabular_resnet_plr.py` (AMP), and `cuML`.
   - **Zero outer-fold early-stopping leakage**: Never pass the outer validation
     fold `(Xva, y_va)` into `eval_set` when generating Level-2 stacker inputs.
     Use fixed well-regularized iteration budgets or a strictly inner train/val
     split (e.g., 88/12 inside `X_tr`) so OOF predictions stay honest and
     stackers cannot amplify early-stopping noise.
   - **Fast CPU CatBoost**: On CPU with 20+ categorical columns, passing raw
     string categoricals with default settings triggers slow 4-way CTR hashing.
     Fit CatBoost on the fold-safe numeric + one-hot matrix for a 10–15x
     speedup (`0.1128` All-1,460 CV), or cap `one_hot_max_size=12` and
     `max_ctr_complexity=2` when native ordered string interactions add diversity.
   - **Target-Centered DART & XGBoost PseudoHuber**: Always center continuous
     targets (`y - y_mean`) and set `xgboost_dart_mode=True` for
     `boosting_type="dart"`, and center (`y - y_mean`, `base_score=0.0`) for
     `XGBRegressor(objective="reg:pseudohubererror")` so tiny initial Hessians
     on non-zero-mean targets never blow up Newton steps.
   - **Safe Linear/Kernel/NN Preprocessing**: Run `audit_train_test_features()`
     from `scripts/oof_diagnostics.py` first. Never impute missing year columns
     with `0.0` (which creates 2,000-year clipping outliers), fix impossible
     data-entry typos (e.g., future years), preserve rare high-signal categories
     instead of aggressive `min_frequency` OHE pruning, and use `boxcox1p(0.15)`
     plus `IQR > 1e-6` scaling fallback instead of blind `RobustScaler` on
     zero-IQR sparse columns.
   - **Non-Negative Convex Meta-Learners, Smooth Tail-Guarding & Uncertainty Gating**:
     On collinear OOF pools (`r > 0.98`), prefer strictly non-negative convex
     (`caruana`, `slsqp`, `slsqp_l2`), `Huber Convex Simplex`, and Uncertainty/Regime-Gated
     GA meta-learners over unconstrained +/- linear stackers (`BayesianRidge`),
     which can inflate test variance (`std(test_pred) > std(y_train)`). Run
     `audit_predictions()` from `scripts/oof_diagnostics.py` before final
     submission; wrap fold-cleaned linear/neural models with smooth `tanh`
     tail-guarding anchored to bounded all-rows oblivious trees so normal-range
     slope accuracy transfers without upper-tail explosion.
   - **Automatic diverged-model guarding**: `scripts/ensemble_climb.py` and
     `scripts/genetic_breed.py` automatically mask out non-finite or diverged
     base contenders before optimization.
6. **Live Notebook Progress Updates**:
   - Add a Markdown status board cell at the start of the notebook section and
     update it live after major phases so the user can follow progress in real
     time.

## Multi-Iteration Research Playbook

### Phase 0–2: Baseline, Error Anatomy & Surgical Feature Research
1. **Iter 0 (Baseline & Error Anatomy)**: Fit a clean baseline on locked CV,
   cache `oof_baseline.npy`, inspect the top-5% worst OOF errors (caps,
   skewness, abnormal/partial regimes, outliers), and log hypotheses.
2. **Target & Loss Alignment**: Test target transforms (`log1p`, Yeo-Johnson),
   metric-aligned/robust losses (Huber, Tweedie, Focal), and two-stage
   censored/capped hybrids where reporting ceilings exist.
3. **Atomic Feature Iterations**: Test focused blocks one at a time—semantic NA
   + ordinal maps, core domain totals/ages, compact interactions, fold-safe
   outlier downweighting, coordinate rotations, inner-OOF target encoding,
   fold-safe multi-k KNN comparables/density, manifold/anomaly features, and
   gain/permutation pruning.

### Round 1: Genuine Model Architecture Diversity (15+ Contenders)
Cache `oof_<model>.npy` and `test_<model>.npy` under `/content/oof_predictions/`
across distinct inductive biases:
1. **GBDT Diversity**: Multi-seed `LightGBM` (GBDT + `extra_trees=True` +
   target-centered `DART`), `XGBoost` (`depthwise` + `lossguide`),
   **`CatBoost` (Oblivious Trees)**, `HistGradientBoosting`, and `ExtraTrees`.
2. **Regularized Linear & Kernel Family**: Fold-safe `PowerTransformer` +
   `RobustScaler` + `OneHotEncoder` feeding `Ridge`, `Lasso`, `ElasticNet`,
   `HuberRegressor`, `KernelRidge (Poly d=2)`, and `SVR (RBF)`.
3. **Modern Tabular Deep Learning**: Import `fit_predict_fold` from
   [scripts/tabular_resnet_plr.py](./scripts/tabular_resnet_plr.py) for the
   PyTorch Tabular ResNet-PLR (Periodic/Fourier Numerical Embeddings).
4. **Novel Residual-Boosted Hybrids**: Fit a smooth global linear model
   (`HuberRegressor` / `ElasticNet`) via inner-OOF inside each fold, then boost
   its residuals with `CatBoost` or shallow `LightGBM`.

### Round 2: Nested-CV Stacking & Genetic Algorithm Model-Combo Breeding
1. **Standard Ensembles & Level-2 Stackers** (strictly nested CV):
   - Run [scripts/ensemble_climb.py](./scripts/ensemble_climb.py) for
     **Caruana Greedy Hill-Climbing** and **SLSQP Convex Optimal Blend**.
   - Pit Level-2 stackers (`Ridge`, **`HuberRegressor`**, `BayesianRidge`)—on
     outlier-prone tasks, **Huber Level-2 stacking** frequently beats L2
     stackers.
2. **Genetic-Algorithm Multi-Paradigm Breeding** (strictly nested CV):
   - Run [scripts/genetic_breed.py](./scripts/genetic_breed.py) (both standard
     and `--huber-fitness` for regression) to evolve novel multi-paradigm
     species: `Open Multi-Paradigm`, `Regime-Gated Dual`, `Uncertainty-Gated`,
     `Transform-Space Hybrid`, and `Trimmed Consensus`.
   - Test an **Apex Super-Ensemble** combining top stackers + evolved GA
     species strictly inside nested CV.
3. **Nested-CV Post-Processing**: Test linear slope/bias calibration + valid
   domain bound clipping (or threshold/isotonic calibration for classification)
   strictly via nested CV.

### Round 3: ELO-Style Model Duel Arena & Single Final Holdout Audit
1. Run [scripts/elo_arena.py](./scripts/elo_arena.py) (`n_duels=300` per pair)
   across **all** clean Round-1 contenders, Round-2 stackers/ensembles, and
   GA-evolved species to compute order-invariant Bradley-Terry ELO ratings,
   95% bootstrap CIs, pairwise win matrices, and target-regime mastery.
2. Evaluate the **#1 S+ ELO Grand Champion** **once** on the untouched holdout
   test set and compare against Baseline, Best Single Model, and (when
   applicable) public benchmark/Kaggle leaderboard ranges.

## Researcher Visualizations in the Notebook (6-Chart Suite)

Append and execute all cells at the end of the open Colab notebook
(`plt.style.use('tableau-colorblind10')`,
`plt.rcParams['text.parse_math'] = False`, takeaway titles, labeled axes with
units & thousands separators, `ha='right'` on rotated heatmap tick labels,
multi-panel legends placed cleanly above/outside bars, font sizes `>= 12`,
hidden top/right spines, saved at `dpi=200` to `/content/figures/`, and
**visually inspected** via `read_file`):

1. **Experiment Ledger & ELO Leaderboard Tables**: Formatted
   `/content/hill_climb_log.csv` + `/content/elo_arena_leaderboard.csv` +
   untouched holdout verification.
2. **Chart 1 — Hill-Climbing Trajectory**
   (`/content/figures/hill_climb_trajectory.png`): Monotonic `KEEP` step
   envelope vs. `REVERT` attempts, annotated breakthroughs, and untouched test
   reference line.
3. **Chart 2 — ELO Model Duel Arena Leaderboard & 95% CI**
   (`/content/figures/elo_arena_leaderboard.png`): Horizontal Bradley-Terry ELO
   ranking with 95% bootstrap CIs colored by family, showing win rate % and OOF
   score as the Grand Champion floats to #1.
4. **Chart 3 — Head-to-Head Model Duel Matrix & Target-Regime Mastery**
   (`/content/figures/elo_arena_duels.png`): Pairwise win-rate heatmap
   `P(Row beats Col)` across top finalists + performance across target regimes.
5. **Chart 4 — Model Diversity & Multi-Family Weight Mix**
   (`/content/figures/hill_climb_ensemble.png`): OOF residual correlation
   heatmap + optimal multi-family blend weights & lift over best single model.
6. **Chart 5 — Baseline → Best Single → Grand Champion Diagnostics**
   (`/content/figures/hill_climb_diagnostics.png`): Actual vs. predicted fit,
   error compression across every target decile, and absolute error histogram.
7. **Chart 6 — Genetic Evolution & Paradigm Natural Selection**
   (`/content/figures/genetic_evolution.png`): Evolutionary fitness convergence
   across generations + stacked-area paradigm survival share in top-10 elites.

## Verification Checklist
1. Confirm `/content/hill_climb_log.csv`, `/content/elo_arena_leaderboard.csv`,
   `/content/elo_arena_win_matrix.csv`, `/content/genetic_evolution_history.csv`,
   `/content/oof_predictions/`, and `/content/champion_pipeline.joblib` exist
   with zero NaNs.
2. Confirm the untouched test set was evaluated once at the end and aligns with
   nested OOF CV.
3. Confirm every appended notebook cell ran green and visually inspect all 6
   PNGs in `/content/figures/`.
4. Summarize the baseline → best single → #1 ELO Grand Champion progression,
   key discoveries, final ensemble composition, and clickable artifact links.
