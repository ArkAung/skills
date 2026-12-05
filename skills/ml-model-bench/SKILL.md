---
name: ml-model-bench
description: >-
  Runs a comprehensive, hardware-aware (CPU and GPU) tabular ML benchmark
  across all major model families, measures accuracy, compute time, memory,
  inference latency, and cloud cost, and creates a complete publication-ready
  visualization suite in the notebook showing the performance/cost/compute
  Pareto optimum and model diagnostics. Use when the user asks to find the best
  ML model, benchmark models on CPU or GPU, or visualize accuracy vs.
  cost/compute trade-offs.
---

# Comprehensive ML Model Benchmark (CPU & GPU)

Run a complete, hardware-aware benchmark across diverse ML model families on
**CPU or GPU** (automatically leveraging CUDA when available), log full
performance/compute/cost telemetry for every model, and clearly visualize all
results and Pareto trade-offs in the open Colab notebook.

## Bundled Helper Scripts
- [scripts/detect_env.py](./scripts/detect_env.py) — Detects CPU cores, RAM,
  CUDA GPU model/VRAM, reference cloud hourly rates, and installed ML libraries
  (`sklearn`, `xgboost`, `lightgbm`, `catboost`, `torch`, `cuml`, `optuna`).
- [scripts/pareto_utils.py](./scripts/pareto_utils.py) — Computes Pareto
  frontier flags (`is_pareto`), composite `efficiency_score` (`0–100`), and
  identifies the three winners from any benchmark CSV.

## Phase 1: Hardware, Package & Data Profiling

1. **Run the environment profiler**:
   ```bash
   python3 <skill_dir>/scripts/detect_env.py
   ```
   - **GPU mode**: Use CUDA acceleration for every supporting model (XGBoost
     `device="cuda"`, CatBoost `task_type="GPU"`, LightGBM GPU if compiled,
     PyTorch AMP tabular MLP, and RAPIDS `cuML` if installed). Optionally run
     a CPU vs. GPU timing check on the top GBDT to quantify speedup and ROI.
   - **CPU mode**: Maximize all available vCPUs (`n_jobs=os.cpu_count()` /
     `thread_count=-1`), use histogram tree algorithms, and prefer fast
     validation-split early-stopping tuning over heavy 10×3-fold CV sweeps so
     benchmarks finish briskly on 2-vCPU runtimes.
2. **Profile the dataset**:
   - Inspect train/test shapes, missing values, column types, and target
     distribution.
   - Determine task type: **regression** vs. **binary/multiclass classification**.
   - If no explicit held-out test set is given, create a fixed 80/20 holdout
     (`random_state=42`, stratified for classification) before any fitting.

## Phase 2: Run the Full Multi-Family Benchmark Suite

Write a standalone, reproducible script at `/content/benchmark_models.py` and
run it on the runtime so the notebook kernel stays responsive during training.

### 1. Leakage-Free Feature Pipeline
- Fit all imputers, encoders, and scalers strictly on training folds via
  `sklearn.pipeline.Pipeline` / `ColumnTransformer`.
- Add clean, leakage-free domain features where helpful (ratios, log transforms
  of heavy-tailed counts, spatial distances) identically on train and test.

### 2. Model Families to Benchmark (Run All Available)
Adapt estimators to regression or classification and execute **every** tier so
the Pareto curve spans the full compute spectrum:

| Tier | Model Family | CPU Configuration | GPU Configuration (when available) |
| :--- | :--- | :--- | :--- |
| **Linear** | Ridge / Logistic Regression | `StandardScaler` + `Ridge` / `LogisticRegression` | `cuml` equivalent if installed, else CPU |
| **Distance** | Distance-weighted KNN | `StandardScaler` + `KNeighbors*(n_jobs=-1)` | `cuml` KNN if installed, else CPU |
| **Neural Net** | Tabular MLP | `MLP*(hidden=(128, 64), early_stopping=True)` | PyTorch MLP (BatchNorm + Dropout + AMP `autocast('cuda')` + CosineAnnealingLR) |
| **Bagging** | Extra Trees & Random Forest | `n_estimators=150–200, n_jobs=-1` | `cuml` RandomForest if installed, else multi-core CPU |
| **Fast Boosting** | HistGBDT, LightGBM (Fast), XGBoost (Fast), CatBoost (Fast) | `tree_method="hist"`, `n_jobs=-1` | XGBoost `device="cuda", tree_method="hist"`; CatBoost `task_type="GPU"`; LightGBM GPU if built with CUDA/OpenCL else CPU |
| **Tuned Boosting** | LightGBM (Tuned), XGBoost (Tuned), CatBoost (Tuned) | Fast 15% validation-split grid with `early_stopping_rounds=40` | 3-fold `RandomizedSearchCV` / `Optuna` with GPU training |
| **Meta-Ensemble** | Stacked Ensemble | `Stacking*(top 3 distinct models, cv=3)` + regularized linear meta-learner | Same, with GPU-accelerated base estimators |

### 3. Complete Telemetry & Pareto Scoring
For every model, capture:
- **Predictive performance**: Test `RMSE`, `MAE`, `MedAE`, `R2` (regression) or
  `ROC-AUC`, `PR-AUC`, `F1`, `LogLoss`, `Accuracy` (classification).
- **Compute & latency**: Wall-clock fit time (`time.perf_counter()`, calling
  `torch.cuda.synchronize()` around GPU work), CPU-seconds
  (`time.process_time()`), peak RAM/VRAM (`MB`), median inference latency over
  5 passes (`infer_ms_per_1k`), throughput (`rows_per_sec`), and serialized
  model footprint (`model_size_mb`).
- **Hardware-aware cost**: Compute `cost_per_1k_runs_usd` and
  `infer_cost_per_1m_usd` from the reference hourly rate returned by
  `detect_env.py`.
- **Score Pareto frontier & winners** using the bundled helper:
  ```bash
  python3 <skill_dir>/scripts/pareto_utils.py \
    --csv /content/model_benchmark_results.csv \
    --metric test_rmse --time-col train_time_s
  ```
  *(Pass `--higher-is-better` for AUC/F1/R2.)*

### 4. Persist Artifacts
- `/content/model_benchmark_results.csv`
- `/content/best_accuracy_model.joblib` and `/content/best_efficiency_model.joblib`
- `/content/best_model_predictions.csv` and `/content/best_feature_importances.csv`

## Phase 3: Comprehensive Notebook Visualizations

Append and run code cells at the end of the open Colab notebook to display the
ranked table and render **all three** publication-ready charts:
- Apply `plt.style.use('tableau-colorblind10')`,
  `plt.rcParams['text.parse_math'] = False` (prevents matplotlib from parsing
  paired `$` currency strings as LaTeX math), takeaway titles, labeled axes
  with units & thousands separators, `MultipleLocator` for clean tick spacing,
  font sizes `>= 12`, hidden top/right spines, and save at `dpi=200` to
  `/content/figures/`.
- **Visually inspect** every saved PNG (`read_file`) to catch and fix any
  overlapping labels or clipped ticks before finishing.

1. **Pareto Frontier: Accuracy vs. Compute Time & Cost**
   (`/content/figures/bench_pareto_cost.png`, `figsize=(10, 6)`): Log-scaled
   training time, model-size bubble scaling, family colors, dashed Pareto
   frontier, and callouts for **Best Accuracy** and **Best Value (Pareto Knee)**.
2. **Multi-Metric Comparison Dashboard**
   (`/content/figures/bench_dashboard.png`, `figsize=(18, 6.4)`): Panel A
   ranked accuracy bar chart; Panel B serving latency (`ms / 1k rows`, log) vs.
   error; Panel C composite Efficiency Score highlighting Pareto models.
3. **Winning Model Diagnostics & Feature Importance**
   (`/content/figures/bench_winner_diagnostics.png`, `figsize=(18, 5.6)`):
   Actual vs. Predicted (`y = x`), residual error distribution (or ROC/PR +
   confusion matrix), and top-10 feature importances.

## Verification Checklist
1. Confirm every candidate model produced valid (non-NaN) metrics in
   `/content/model_benchmark_results.csv`.
2. Confirm both `.joblib` models exist and load cleanly.
3. Confirm every appended notebook cell ran green and visually inspect all
   three PNGs in `/content/figures/`.
4. Report the hardware backend used, added cell IDs, the three winners with
   exact metrics, and clickable links to all saved artifacts and figures.
