# Playground S6E12: Complete Experiment Log, Benchmarks, and Telemetry Reference

Competition: `playground-series-s6e12` (Predicting Employee Attrition) · Metric: **ROC AUC** · Deadline: **`2026-12-31 23:59 UTC`** · Canonical CV: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` · Outer Stacking CV: `StratifiedKFold(n_splits=5, shuffle=True, random_state=7)`.

## 1. Dataset & Tokenizer Audit (`2026-12-25 UTC`)

- `train.csv`: `699,689` rows × `29` cols (`0` nulls, `124,487` positives, `17.7918%`)
- `test.csv`: `299,867` rows × `28` cols (`0` nulls)
- `employee_attrition_hr_2026.csv` (external original prior): `5,000` rows × `29` cols (`27/27` matched feature columns)
- Reusable tokenizer: **`39` field tokens**, **`1,565` global vocabulary size** (every `0.1`-grid column split into `int` + `dec`, `monthly_income` split into 3-digit `prefix3` + `tail`).

### Monthly Income Tokenizer Ablation (5-Fold OOF TE ROC AUC)

| Key | ROC AUC |
| :--- | ---: |
| `prefix3` (first 3 digits) | **`0.543744`** |
| `prefix2` | `0.542141` |
| `round100` | `0.541938` |
| `round500` | `0.540317` |
| `raw_value` | `0.540199` |
| `tail` (digits after pos 3) | `0.516545` |

## 2. Active Wave Tracker

| Wave | Status | Compute | Scope |
| :--- | :--- | :--- | :--- |
| Wave 1 | Running | Colab Tesla T4 (`s6e12-gpu`) | `GAM-1D`, `GA2M-100p`, Orig-5k Parzen, 7-model GBDT army (`LightGBM`, `XGBoost`, `CatBoost`) |
| Wave 2 | Queued | Colab GPU (+ TPU if available) | `DAE`, `HALNet-v2`, `TabM-Token K=32`, `RealMLP-PLR`, TPU `JAX` swarm, CPU vs GPU bench |
| Wave 3 | Queued | Colab GPU | `GenTF-RoPE (32 ord)`, `BiDir-MLM-LLR`, `AdaCausalMixer-10Ord`, `RecGen-GRU`, `39×3` Field-LLR fusion |
| Wave 4 | Queued | Colab GPU | 40-Gen × 64-Genome RSI, Risk-Conditional MoE, 10-Fold champion retrain |

## 3. Model Results Log

*Populated automatically as each wave's OOF/test pairs pass strict distribution checks.*

## 4. Kaggle Submissions Ledger

| Version | Wave | Nested CV AUC | Public LB AUC | Rank | Notes |
| :--- | :--- | ---: | ---: | ---: | :--- |
| *pending Wave 1* | Wave 1 | - | - | - | Will submit immediately on Wave 1 completion |
