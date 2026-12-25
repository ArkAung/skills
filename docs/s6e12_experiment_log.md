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
| Wave 2 | **Complete** (`v2_wave2` submitted) | Colab Tesla T4 (`s6e12-gpu`) | `DAE`, `HALNet-v2`, `TabM-Token (K=16)`, `RealMLP-PLR`, `DCNv2-Token`, `SwiGLU-TabMoE` (`6` models, `619.6s`) |
| Wave 3 | **Running** | Colab Tesla T4 (`s6e12-gpu`) | `GenTF-RoPE`, `BiDir-MLM-LLR`, `AdaCausalMixer`, `RecGen-GRU`, `39×3` Field-LLR fusion |
| Wave 4 | Queued | Colab Tesla T4 (`s6e12-gpu`) | 40-Gen × 64-Genome RSI, 10-Fold GPU champion retrain (`xgb_l6`, `cb_d4`, `realmlp_plr`, `gentf`) |

## 3. Model Results Log

| Model | Family | Wave | 5-Fold OOF AUC | Mean Fold AUC | Elo (12 Slices) | Win Rate | Notes |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `xgb_lossguide_l6` | `gbdt_xgb` | 1 | **`0.836478`** | `0.836488` | **`1911.8`** | `0.951` | Lossguide 6-leaf, `max_bin=512`, GPU `hist` |
| `cb_oblivious_d4_gpu` | `gbdt_catboost` | 1 | **`0.836427`** | `0.836435` | **`1865.2`** | `0.944` | Ordered string cats, `max_ctr_complexity=1`, GPU `Logloss` |
| `xgb_d3_gam_start` | `gam_gbdt` | 1 | `0.835835` | `0.835848` | `1670.7` | `0.729` | Depth-3 residual over `gam_1d_exact` |
| `xgb_d2_add_gam` | `gam_gbdt` | 1 | `0.835827` | `0.835846` | `1649.7` | `0.701` | Depth-2 pairwise residual over `gam_1d_exact` |
| `cb_oblivious_d6_gam_gpu` | `gam_gbdt` | 1 | `0.835714` | `0.835719` | `1595.6` | `0.632` | Depth-6 numeric+nested-TE residual over `gam_1d_exact` |
| `dae_probe_mlp` | `neural_dae` | 2 | **`0.835298`** | `0.835530` | `1591.0` | `0.590` | Swap-noise DAE (`999,556` unlabeled rows) + RealMLP probe |
| `realmlp_token_plr` | `neural_realmlp` | 2 | `0.835077` | **`0.835684`** | `1590.4` | `0.611` | Periodic PLR + Mish + token emb (NO `emb_ex`) |
| `gam_1d_exact` | `additive_gam` | 1 | `0.834726` | `0.834731` | `1308.4` | `0.257` | GPU L-BFGS exact-value + token staircase lookup |
| `tabm_token_k32` | `neural_tabm` | 2 | `0.834676` | `0.835177` | `1489.3` | `0.417` | BatchEnsemble `K=16`, strong WD `0.15` on `emb_ex` |
| `dcnv2_token_gpu` | `neural_dcnv2` | 2 | `0.834277` | `0.834879` | `1308.9` | `0.271` | Low-rank explicit cross network, rescued `+0.0586` from `0.776` |
| `swiglu_tab_moe_gpu` | `neural_moe` | 2 | `0.834173` | `0.834604` | - | - | 4-expert SwiGLU router, strong WD + early stop |
| `halnet_v2_hier` | `neural_halnet` | 2 | `0.833814` | `0.834763` | - | - | Hierarchical SwiGLU + token/exact bypass |
| `ga2m_res_25p` | `additive_gam` | 1 | `0.833677` | `0.833681` | - | - | Residual 25-pair lookup (~20k params, overfit `-1049e-6`) |

### Outer-Nested Stacker Shootout (`seed=7`, Wave 2 `n=13`)

| Stacker | Outer-Nested AUC | Delta vs Best Single (`xgb_lossguide_l6`) |
| :--- | ---: | ---: |
| **`signed_l2_C0.03`** | **`0.836948`** | **`+469.5e-6`** |
| `logit_rank_hybrid` | `0.836948` | `+469.5e-6` |
| `risk_cond_moe` | `0.836945` | `+467.0e-6` |
| `nonneg_l2_stack` | `0.836937` | `+459.0e-6` |
| `equal_logit_mean` | `0.836611` | `+133.0e-6` |
| `caruana_hc` | `0.835268` | `-1210.0e-6` |

## 4. Hardware Cost-Performance Benchmark

| Backend | Device | Rows | Epochs | Elapsed | Throughput (rows/s) | Est. CU/hr | Est. CU / 5-ep fold |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `torch_cuda` | Tesla T4 | `559,751` | `5` | `1.669s` | **`1,676,426.9`** | `1.55` | `0.000719` |
| `torch_cpu` | 2-vCPU Xeon | `100,000` | `2` | `5.573s` | `35,886.3` | `0.08` | `0.000124` |

## 5. Kaggle Submissions Ledger

| Version | Ref | Wave | Nested CV AUC | Public LB AUC | Rank | Notes |
| :--- | ---: | :--- | ---: | ---: | ---: | :--- |
| `v1_wave1` | `60431290` | Wave 1 (`n=7`) | `0.836885` | `0.83828` | `1,131 / 2,821` (Top `40.1%`) | `signed_l2_C0.1` (`299,867` rows, `mean=0.17804`) |
| **`v2_wave2`** | `60432284` | Wave 2 (`n=13`) | **`0.836948`** | **`0.83834`** | **`1,101 / 2,823`** (Top `39.0%`) | `signed_l2_C0.03` (`+63e-6` CV -> `+60e-6` LB, `+30` ranks!) |
