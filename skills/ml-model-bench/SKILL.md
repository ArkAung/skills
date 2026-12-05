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

## Phase 1: Hardware, Package & Data Profiling

1. **Detect hardware backend**:
   - Check CPU topology (`os.cpu_count()`, `lscpu`) and system RAM (`free -h`).
   - Check GPU availability (`nvidia-smi --query-gpu=name,memory.total --format=csv,noheader`,
     `torch.cuda.is_available()`).
   - Select the active compute profile:
     - **GPU mode**: Use CUDA acceleration for every supporting model (XGBoost,
       CatBoost, LightGBM GPU if compiled, PyTorch tabular MLP, and RAPIDS
       `cuML` if installed). Optionally run a CPU vs. GPU timing comparison on
       the top GBDT to quantify speedup and cost ROI.
     - **CPU mode**: Maximize all available vCPUs (`n_jobs=os.cpu_count()` /
       `thread_count=-1`) and prefer histogram-based tree algorithms.
2. **Detect installed packages**:
   Check `scikit-learn`, `xgboost`, `lightgbm`, `catboost`, `torch`, `cuml`,
   `matplotlib`, and `seaborn`. Never silently skip a family—log available vs.
   unavailable packages clearly.
3. **Profile the dataset**:
   - Inspect train/test shapes, missing values, column types, and target
     distribution.
   - Determine task type: **regression** vs. **binary/multiclass classification**.
   - If no explicit held-out test set is given, create a fixed 80/20 test split
     (`random_state=42`, stratified for classification) before any feature
     fitting, scaling, or cross-validation.

## Phase 2: Run the Full Multi-Family Benchmark Suite

Write a standalone, reproducible script at `/content/benchmark_models.py` and
run it on the runtime (keeping the notebook kernel responsive during training).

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
| **Bagging** | Extra Trees & Random Forest | `n_estimators=200, n_jobs=-1` | `cuml` RandomForest if installed, else multi-core CPU |
| **Fast Boosting** | HistGBDT, LightGBM (Fast), XGBoost (Fast), CatBoost (Fast) | `tree_method="hist"`, `n_jobs=-1` | XGBoost `device="cuda", tree_method="hist"`; CatBoost `task_type="GPU"`; LightGBM GPU if built with OpenCL/CUDA else CPU |
| **Tuned Boosting** | LightGBM (Tuned), XGBoost (Tuned), CatBoost (Tuned) | 3-fold `RandomizedSearchCV` on CPU | 3-fold `RandomizedSearchCV` / `Optuna` with GPU training |
| **Meta-Ensemble** | Stacked Ensemble | `Stacking*(top 3 distinct models, cv=3)` + regularized linear meta-learner | Same, with GPU-accelerated base estimators |

### 3. Complete Telemetry Recorded per Model
For every model, capture and validate:
- **Predictive performance**:
  - Regression: Test `RMSE`, `MAE`, `R2`, and `MedAE`.
  - Classification: Test `ROC-AUC`, `PR-AUC`, `F1` (macro/weighted), `LogLoss`,
    and `Accuracy`.
- **Compute & latency**:
  - Wall-clock training time (`train_time_s`, calling `torch.cuda.synchronize()`
    around GPU work).
  - Total CPU-seconds (`cpu_time_s` via `time.process_time()`).
  - Peak memory: RAM (`MB`) and Peak GPU VRAM (`MB`, via
    `torch.cuda.max_memory_allocated()` when GPU is used).
  - Median inference latency (`infer_ms_per_1k` rows across 5 warm passes) and
    throughput (`rows_per_sec`).
  - Serialized model footprint (`model_size_mb`).
- **Hardware-aware cost estimation**:
  - State the hardware hourly rate explicitly:
    - CPU reference: `$0.0475 / vCPU-hr` (GCP `n1/e2-standard` class).
    - GPU reference (matched to `nvidia-smi`): T4 `$0.35/hr`, L4 `$0.80/hr`,
      V100 `$2.48/hr`, A100 `$3.67/hr` (or user-provided rate).
  - Compute `cost_per_1k_runs_usd` (training cost per 1,000 full retrains) and
    `infer_cost_per_1m_usd` (serving compute cost per 1,000,000 rows).
- **Pareto optimality & efficiency ranking**:
  - Mark `is_pareto = True` for every non-dominated model (no other model has
    both better primary accuracy AND lower training compute/cost).
  - Compute a normalized `efficiency_score` (`0–100`) from weighted distance to
    the ideal point (75% normalized error, 25% normalized `log10(train_time_s)`
    or `log10(cost)`).
  - Identify three explicit winners:
    1. **Best Raw Accuracy**
    2. **Best Performance/Cost/Compute Optimal (Pareto Knee)**
    3. **Best Low-Latency / Lightweight Model** (among strong accuracy models)

### 4. Persist Artifacts
Save all benchmark outputs to disk:
- `/content/model_benchmark_results.csv` (full sorted table with all metrics)
- `/content/best_accuracy_model.joblib`
- `/content/best_efficiency_model.joblib`
- `/content/best_model_predictions.csv` (`y_true`, `y_pred_best_acc`,
  `y_pred_best_eff`, and feature importances CSV if tree-based)

## Phase 3: Comprehensive Notebook Visualizations

Add and execute code cells in the open Colab notebook to clearly display the
ranked table and render **all three** publication-ready figures (using
`plt.style.use('tableau-colorblind10')`, takeaway titles, labeled axes with
units and thousands separators, font sizes `>= 12`, hidden top/right spines,
and saved at `dpi=200` to `/content/figures/`):

1. **Pareto Frontier: Accuracy vs. Compute Time & Cost**
   (`/content/figures/bench_pareto_cost.png`, `figsize=(10, 6)`):
   - Log-scaled x-axis for training time (s) with a secondary top axis (or clear
     annotations) showing estimated cost per 1,000 runs (USD).
   - Y-axis for primary test metric (e.g., Test RMSE in USD or ROC-AUC).
   - Color points by model family, scale marker size by model footprint (MB),
     connect all Pareto-optimal points with a dashed frontier curve, and
     annotate every model cleanly with callout arrows for **Best Accuracy** and
     **Pareto Efficiency Winner**.
2. **Multi-Metric Comparison Dashboard**
   (`/content/figures/bench_dashboard.png`, `figsize=(14, 6)` or stacked
   `(10, 6)` panels):
   - Panel A: Horizontal bar chart of all benchmarked models ranked by primary
     test score with exact numeric labels.
   - Panel B: Inference latency (`ms / 1,000 rows`, log scale) vs. primary test
     metric to highlight production serving trade-offs.
   - Panel C: Composite Performance/Cost/Compute Efficiency Score ranking.
3. **Winning Model Diagnostics & Feature Importance**
   (`/content/figures/bench_winner_diagnostics.png`, `figsize=(12, 5.5)`):
   - Regression: Actual vs. Predicted scatter with `y = x` reference line +
     residual error distribution (or top-10 feature importances).
   - Classification: ROC & Precision-Recall curves + normalized confusion matrix
     + top-10 feature importances.

## Verification Checklist
1. Confirm `/content/benchmark_models.py` finished cleanly and **every**
   candidate model produced valid (non-NaN) metrics in
   `/content/model_benchmark_results.csv`.
2. Confirm both `/content/best_accuracy_model.joblib` and
   `/content/best_efficiency_model.joblib` exist and load cleanly.
3. Confirm every added notebook cell ran green with zero errors and all three
   PNGs exist under `/content/figures/`.
4. In the final reply, name the hardware backend used (CPU/GPU), the notebook
   cells added, the **Best Accuracy** and **Performance/Cost/Compute Optimal**
   winners with exact metrics, and clickable paths to all saved artifacts and
   figures.
