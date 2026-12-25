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
| Wave 1 | **Complete** (`v1_wave1` submitted) | Colab Tesla T4 (`s6e12-gpu`) | `GAM-1D`, `GA2M-25p`, 3 GPU `XGBoost`, 2 GPU `CatBoost` (`7` models; CPU `LightGBM` cut after >190s F0) |
| Wave 2 | **Running** | Colab Tesla T4 (`s6e12-gpu`) | `DAE`, `HALNet-v2`, `TabM-Token K=32`, `RealMLP-PLR`, `DCNv2-Token`, `SwiGLU-TabMoE` |
| Wave 3 | Queued | Colab Tesla T4 (`s6e12-gpu`) | `GenTF-RoPE (32 ord)`, `BiDir-MLM-LLR`, `AdaCausalMixer-10Ord`, `RecGen-GRU`, `39×3` Field-LLR fusion |
| Wave 4 | Queued | Colab Tesla T4 (`s6e12-gpu`) | 40-Gen × 64-Genome RSI, Risk-Conditional MoE, 10-Fold champion retrain |

## 3. Model Results Log

| Model | Family | Wave | 5-Fold OOF AUC | Elo (12 Slices) | Win Rate | Notes |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `xgb_lossguide_l6` | `gbdt_xgb` | 1 | **`0.836478`** | **`1747.6`** | `0.903` | Lossguide 6-leaf, `max_bin=512`, GPU `hist` |
| `cb_oblivious_d4_gpu` | `gbdt_catboost` | 1 | **`0.836427`** | **`1720.9`** | `0.903` | Ordered string cats, `max_ctr_complexity=1`, GPU `Logloss` |
| `xgb_d3_gam_start` | `gam_gbdt` | 1 | `0.835835` | `1546.4` | `0.583` | Depth-3 residual over `gam_1d_exact` |
| `xgb_d2_add_gam` | `gam_gbdt` | 1 | `0.835827` | `1519.5` | `0.528` | Depth-2 pairwise residual over `gam_1d_exact` |
| `cb_oblivious_d6_gam_gpu` | `gam_gbdt` | 1 | `0.835714` | `1462.2` | `0.417` | Depth-6 numeric+nested-TE residual over `gam_1d_exact` |
| `gam_1d_exact` | `additive_gam` | 1 | `0.834726` | `1305.8` | `0.167` | GPU L-BFGS exact-value + token staircase lookup |
| `ga2m_res_25p` | `additive_gam` | 1 | `0.833677` | `1197.6` | `0.000` | Residual 25-pair lookup (~20k params, overfit `-1049e-6`) |

### Outer-Nested Stacker Shootout (`seed=7`, Wave 1 `n=7`)

| Stacker | Outer-Nested AUC | Delta vs Best Single (`xgb_lossguide_l6`) |
| :--- | ---: | ---: |
| **`signed_l2_C0.1`** | **`0.836885`** | **`+406.9e-6`** |
| `logit_rank_hybrid` | `0.836885` | `+406.9e-6` |
| `risk_cond_moe` | `0.836883` | `+405.0e-6` |
| `nonneg_l2_stack` | `0.836880` | `+402.0e-6` |
| `equal_logit_mean` | `0.836349` | `-129.0e-6` |
| `caruana_hc` | `0.834615` | `-1863.0e-6` |

## 4. Hardware Cost-Performance Benchmark

| Backend | Device | Rows | Epochs | Elapsed | Throughput (rows/s) | Est. CU/hr | Est. CU / 5-ep fold |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `torch_cuda` | Tesla T4 | `559,751` | `5` | `1.669s` | **`1,676,426.9`** | `1.55` | `0.000719` |
| `torch_cpu` | 2-vCPU Xeon | `100,000` | `2` | `5.573s` | `35,886.3` | `0.08` | `0.000124` |

## 5. Kaggle Submissions Ledger

| Version | Ref | Wave | Nested CV AUC | Public LB AUC | Rank | Notes |
| :--- | ---: | :--- | ---: | ---: | ---: | :--- |
| **`v1_wave1`** | `60431290` | Wave 1 (`n=7`) | **`0.836885`** | **`0.83828`** | **`1,131 / 2,821`** (Top `40.1%`) | `signed_l2_C0.1` (`299,867` rows, `mean=0.17804`) |
