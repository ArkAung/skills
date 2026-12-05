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

## Core Scientific Guardrails

1. **Lock one validation scheme before Iteration 0**:
   - Choose CV folds that match data structure (`StratifiedKFold` for
     classification, `KFold` for IID regression, `GroupKFold` / spatial blocks
     for grouped/geospatial leakage risk, `TimeSeriesSplit` for time series).
   - Keep any held-out test set **completely untouched** during all hill-climbing
     iterations. Touch test **once** at the end to verify true generalization.
   - Save fold indices (`/content/cv_folds.npy`) so every model and iteration
     is compared on identical out-of-fold (OOF) splits.
2. **Strict Keep / Revert gate**:
   - Promote a change to the new champion **only** if it improves the primary
     CV metric beyond noise (improves overall OOF score AND improves at least
     3 of 5 folds, or matches CV with lower fold variance).
   - Immediately revert failed hypotheses, but **always log them** so failed
     ideas are never repeated.
3. **Zero data leakage**:
   - Every target encoder, KNN-target feature, scaler, PCA/clusterer,
     outlier/cap model, and post-processor **must** be fit strictly inside each
     training fold.
4. **Hardware-aware execution (CPU & GPU)**:
   - Detect hardware up front (`nvidia-smi`, `torch.cuda.is_available()`,
     `os.cpu_count()`). Use CUDA for XGBoost (`device="cuda"`), CatBoost
     (`task_type="GPU"`), PyTorch tabular networks (AMP + CosineAnnealingLR),
     and `cuML` when available; saturate all CPU cores (`n_jobs=-1`) otherwise.
5. **Maintain a persistent Experiment Ledger**:
   - Append every iteration to `/content/hill_climb_log.csv` with columns:
     `iter_id, phase, hypothesis, cv_score, cv_std, delta_vs_best, folds_improved, decision, train_time_s, backend`.
   - Maintain brief researcher notes in `/content/hill_climb_notes.md` capturing
     error-analysis insights that motivate the next hypothesis.

## Multi-Iteration Research Playbook

Run iterations in modular Python scripts (e.g., `/content/hill_climb/`) so
intermediate OOF predictions (`/content/oof_predictions/*.npy`) are cached and
never lost.

### Iteration 0: Baseline & Error Anatomy
1. Build a clean, fast baseline (e.g., default LightGBM / Ridge) on the locked
   CV folds and record baseline OOF score.
2. Run **deep residual / error analysis** on OOF predictions:
   - Inspect the top-5% worst errors: Are errors concentrated at target caps/
     boundaries, extreme tails, specific geographic/temporal clusters, rare
     categories, or heteroscedastic regimes?
   - Check target distribution (skewness, censoring/clipping spikes, class
     imbalance) and feature-vs-residual correlations.
   - Write 3–5 concrete, falsifiable hypotheses for subsequent iterations.

### Phase 1: Target, Loss & Regime Engineering (Iterations 1–2)
Test targeted hypotheses motivated by Iteration 0's error anatomy:
- **Target transforms**: `log1p`, Yeo-Johnson / Box-Cox, quantile transform
  (always invert predictions before scoring on original metric).
- **Loss alignment**: Match objective directly to the evaluation metric
  (L2/RMSE, L1/MAE, Huber/Pseudo-Huber for heavy outliers, Tweedie for
  zero-inflated positives, Focal/balanced loss for imbalanced classification).
- **Censored / Capped targets (Novel Hybrid)**: If a spike exists at a hard
  reporting ceiling (e.g., `$500,001` cap), test a **two-stage architecture**:
  Stage 1 classifier predicts `P(at_cap)` out-of-fold; Stage 2 regressor models
  uncapped values (or adds `P(at_cap)` as a meta-feature).

### Phase 2: High-Leverage & Novel Feature Research (Iterations 3–6)
Iterate one coherent feature group per experiment and keep only CV winners:
1. **Domain ratios, interactions & nonlinear transforms**: Per-unit rates,
   log-counts, difference/ratio pairs among top importance features.
2. **Coordinate / geometric & manifold representations**:
   - Multi-angle coordinate rotations (`15°, 30°, 45°, 60°`) so axis-aligned
     trees capture diagonal spatial/decision boundaries cleanly.
   - Distances to data-driven cluster centroids (K-Means / GMM log-likelihoods)
     and domain landmarks.
3. **Out-of-Fold KNN Target & Local Density Features (High-Impact Novelty)**:
   - Strictly inside each fold, compute distance-weighted k-NN mean, median,
     and std of the target across multiple radii/k values (`k = 5, 15, 50`) plus
     distance to the k-th neighbor (local density). Often delivers major jumps
     on spatial and continuous tabular datasets.
4. **Out-of-Fold Target & Frequency Encoding**: Smoothed target encoding for
   high-cardinality categoricals or discretized interaction bins.
5. **Anomaly & Representation Features**: Isolation Forest / Local Outlier
   Factor scores, truncated SVD / PCA projections, or (on GPU) denoising
   autoencoder bottleneck features.
6. **Feature Pruning Iteration**: Run permutation / gain / null-importance
   pruning to drop noisy features and test whether a leaner feature set lifts
   CV and reduces variance.

### Phase 3: Genuine Model Architecture Diversity (Iterations 7–11)
Train distinct model inductive biases on the champion feature set, caching
`oof_<model>.npy` and `test_<model>.npy` for every strong candidate:
1. **Leaf-wise GBDT**: Tuned `LightGBM` (standard GBDT + `extra_trees=True`
   variant + DART if time allows).
2. **Depth-wise / Lossguide GBDT**: Tuned `XGBoost` (`tree_method="hist"`,
   varying `grow_policy="depthwise"` vs. `"lossguide"`).
3. **Oblivious-tree GBDT**: Tuned `CatBoost` (if installed—symmetric trees
   provide strong ensembling diversity with LightGBM/XGBoost).
4. **Histogram / Bagged Trees**: Tuned `HistGradientBoosting` and `ExtraTrees`
   / `RandomForest` (high diversity when errors differ from boosting).
5. **Modern Tabular Deep Learning (Novel Architecture)**:
   - **PyTorch Tabular ResNet with Periodic/Fourier Numerical Embeddings
     (PLR)** (Gorishniy et al.): sinusoidal/periodic embeddings on continuous
     features + residual MLP blocks (LayerNorm, SiLU, Dropout, weight decay,
     CosineAnnealingLR, SWA/EMA). Runs fast on GPU and feasibly on CPU for
     medium tabular sets; produces low-correlation errors that boost ensembles!
6. **Smooth / Kernel / Residual-Boosted Hybrids**:
   - `SplineTransformer` + Ridge / ElasticNet or Nystroem RBF Kernel Ridge.
   - **Residual Hybrid**: Fit a smooth global model or neural net first, then
     train a GBDT on its out-of-fold residuals (or vice versa).

### Phase 4: Hyperparameter Refinement & Multi-Seed Stability (Iterations 12–13)
- Run targeted Bayesian (`Optuna` if installed) or randomized tuning on the
  top 2–3 distinct families strictly against the locked CV folds.
- Apply **multi-seed averaging** (3–5 seeds per top model) to reduce variance
  before ensembling.

### Phase 5: Hill-Climbing Ensembling & Post-Processing (Iterations 14–16)
1. **Forward Greedy Hill-Climbing Ensemble (Caruana algorithm)**:
   - Start from the single best OOF model; iteratively add the model (with
     replacement or continuous SLSQP/Nelder-Mead non-negative weights) that
     yields the largest CV improvement until no further gain occurs.
   - Inspect the OOF error correlation matrix to confirm true diversity.
2. **Regularized Level-2 Stacking**:
   - Compare greedy hill-climbing blend vs. out-of-fold `Ridge` / `ElasticNet`
     / non-negative least squares (`scipy.optimize.nnls`) / shallow meta-tree
     stacker (using nested CV to guard against meta-overfitting).
3. **Out-of-Fold Post-Processing**:
   - Clip predictions to valid physical/reporting bounds (e.g., `[min_y, cap]`).
   - Test isotonic/Platt calibration or threshold optimization (classification)
     and piecewise/quantile residual correction (regression)—keep **only** if
     nested OOF CV improves.

### Final Holdout Evaluation
- Once hill climbing terminates, generate predictions from the final champion
  ensemble on the untouched test set **exactly once**.
- Compare final OOF CV vs. final Test score to verify zero overfitting.

## Researcher Visualizations in the Notebook

Append and run clean, publication-ready cells at the end of the open Colab
notebook (using `plt.style.use('tableau-colorblind10')`, takeaway titles,
labeled axes with units and thousands separators, font sizes `>= 12`, hidden
top/right spines, `plt.rcParams['text.parse_math'] = False`, saved at `dpi=200`
to `/content/figures/`):

1. **Experiment Ledger Table**: Display `/content/hill_climb_log.csv` formatted
   cleanly showing every iteration, hypothesis, CV score, delta, and
   `KEEP`/`REVERT` status.
2. **Chart 1 — Hill-Climbing Trajectory**
   (`/content/figures/hill_climb_trajectory.png`, `figsize=(11, 6)`):
   - Plot CV score across every iteration; highlight the monotonic champion
     envelope (`KEEP` breakthroughs) vs. muted markers for `REVERT` attempts,
     annotated with the exact breakthrough idea at each step down/up.
3. **Chart 2 — Model Diversity & Ensemble Lift**
   (`/content/figures/hill_climb_ensemble.png`, `figsize=(15, 6)`):
   - Panel A: OOF residual correlation heatmap across candidate families.
   - Panel B: Individual family CV scores vs. Final Hill-Climbed Ensemble score
     and optimal blend weights.
4. **Chart 3 — Baseline vs. Final Champion Error Anatomy**
   (`/content/figures/hill_climb_diagnostics.png`, `figsize=(15, 5.5)`):
   - Side-by-side residual/error comparison (Iter 0 Baseline vs. Final
     Champion) showing exact error reduction across target deciles/regimes.

## Verification Checklist
1. Confirm `/content/hill_climb_log.csv` contains every iteration (`KEEP` and
   `REVERT`) with consistent locked-CV scores and zero NaNs.
2. Confirm `/content/hill_climb_notes.md`, cached OOF predictions under
   `/content/oof_predictions/`, and the final champion pipeline artifact exist.
3. Confirm the untouched test set was evaluated only once at the end and aligns
   closely with OOF CV.
4. Confirm every appended notebook cell ran green and all three PNGs exist in
   `/content/figures/`.
5. Summarize the baseline → final champion CV & test progression, the top
   novel breakthroughs that drove the largest gains, the final ensemble recipe,
   and clickable paths to all artifacts and charts.
