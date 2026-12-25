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
| Wave 3 | **Complete** (`v3_wave3` submitted) | Colab Tesla T4 (`s6e12-gpu`) | `GenTF-8M`, `RecGen-GRU`, `AdaCausalMixer`, `39×3` Field-LLR Fusion (`7` models; `fieldllr_lr` #1: `0.836574`) |
| Wave 4 | **Running** | Colab Tesla T4 (`s6e12-gpu`) | 10-Fold GPU Champions (`xgb_l6`, `cb_d4`, `realmlp_plr`) + zero-leak `xgb_grand_fusion_5f` + 40-Gen RSI |

## 3. Model Results Log

| Model | Family | Wave | 5-Fold OOF AUC | Mean Slice AUC | Elo (12 Slices) | Win Rate | Notes |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`fieldllr_lr_reweight`** | `gen_fusion` | 3 | **`0.836574`** | **`0.836581`** | **`2003.2`** | **`0.943`** | Linear `LogisticRegression` on `168` generative Field-LLRs (#1!) |
| `xgb_lossguide_l6` | `gbdt_xgb` | 1 | `0.836478` | `0.836489` | `1943.8` | `0.895` | Lossguide 6-leaf, `max_bin=512`, GPU `hist` |
| `fieldllr_xgb_fusion` | `gen_fusion` | 3 | `0.836477` | `0.836500` | `1929.4` | `0.899` | GPU XGBoost d3 on `168` Field-LLRs + `117` base |
| `cb_oblivious_d4_gpu` | `gbdt_catboost` | 1 | `0.836427` | `0.836433` | `1877.5` | `0.873` | Ordered string cats, `max_ctr_complexity=1`, GPU `Logloss` |
| `fieldllr_cb_fusion` | `gen_fusion` | 3 | `0.836349` | `0.836373` | `1830.8` | `0.829` | GPU CatBoost d4 on `168` Field-LLRs + `117` base |
| `gentf_8ord_masked` | `generative_tf` | 3 | **`0.836015`** | `0.836021` | `1721.9` | `0.706` | Masked `P(x|y)` Transformer, `K=8` orders (`+2,414e-6` vs unmasked) |
| `xgb_d3_gam_start` | `gam_gbdt` | 1 | `0.835835` | `0.835850` | `1613.2` | `0.632` | Depth-3 residual over `gam_1d_exact` |
| `xgb_d2_add_gam` | `gam_gbdt` | 1 | `0.835827` | `0.835843` | `1591.4` | `0.605` | Depth-2 pairwise residual over `gam_1d_exact` |
| `cb_oblivious_d6_gam_gpu` | `gam_gbdt` | 1 | `0.835714` | `0.835721` | `1545.6` | `0.548` | Depth-6 numeric+nested-TE residual over `gam_1d_exact` |
| `adacausal_mixer_1ord` | `generative_mixer` | 3 | `0.835366` | - | - | - | Zero-attention masked causal matmul mixer (`MI-desc`) |
| `dae_probe_mlp` | `neural_dae` | 2 | `0.835298` | `0.835502` | `1535.0` | `0.500` | Swap-noise DAE (`999,556` unlabeled rows) + RealMLP probe |
| `fieldllr_mlp_fusion` | `gen_fusion` | 3 | `0.835090` | - | - | - | Residual MLP on `168` Field-LLRs |
| `realmlp_token_plr` | `neural_realmlp` | 2 | `0.835077` | `0.835557` | - | - | Periodic PLR + Mish + token emb (NO `emb_ex`) |
| `gam_1d_exact` | `additive_gam` | 1 | `0.834726` | `0.834730` | - | - | GPU L-BFGS exact-value + token staircase lookup |
| `tabm_token_k32` | `neural_tabm` | 2 | `0.834676` | `0.835098` | - | - | BatchEnsemble `K=16`, strong WD `0.15` on `emb_ex` |
| `dcnv2_token_gpu` | `neural_dcnv2` | 2 | `0.834277` | `0.834778` | - | - | Low-rank explicit cross network, rescued `+0.0586` from `0.776` |
| `swiglu_tab_moe_gpu` | `neural_moe` | 2 | `0.834173` | - | - | - | 4-expert SwiGLU router, strong WD + early stop |
| `halnet_v2_hier` | `neural_halnet` | 2 | `0.833814` | - | - | - | Hierarchical SwiGLU + token/exact bypass |
| `recgen_gru_biorder` | `generative_gru` | 3 | `0.833701` | - | - | - | Masked GRU (`MI-desc` `0.834692`, `MI-asc` `0.825106`) |
| `ga2m_res_25p` | `additive_gam` | 1 | `0.833677` | - | - | - | Residual 25-pair lookup (~20k params, overfit `-1049e-6`) |

### Outer-Nested Stacker Shootout (`seed=7`, Wave 3 `n=20`)

| Stacker | Outer-Nested AUC | Delta vs Best Single (`fieldllr_lr_reweight`) |
| :--- | ---: | ---: |
| **`signed_l2_C0.03`** | **`0.837079`** | **`+505.1e-6`** |
| `logit_rank_hybrid` | `0.837079` | `+505.1e-6` |
| `risk_cond_moe` | `0.837078` | `+504.0e-6` |
| `nonneg_l2_stack` | `0.837036` | `+462.0e-6` |
| `equal_logit_mean` | `0.836911` | `+337.0e-6` |
| `caruana_hc` | `0.834111` | `-2463.0e-6` |

## 4. Hardware Cost-Performance Benchmark

| Backend | Device | Rows | Epochs | Elapsed | Throughput (rows/s) | Est. CU/hr | Est. CU / 5-ep fold |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `torch_cuda` | Tesla T4 | `559,751` | `5` | `1.669s` | **`1,676,426.9`** | `1.55` | `0.000719` |
| `torch_cpu` | 2-vCPU Xeon | `100,000` | `2` | `5.573s` | `35,886.3` | `0.08` | `0.000124` |

## 5. Kaggle Submissions Ledger

| Version | Ref | Wave | Nested CV AUC | Public LB AUC | LB − CV | Rank | Notes |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | :--- |
| `v1_wave1` | `60431290` | Wave 1 (`n=7`) | `0.836885` | `0.83828` | `+0.00140` | `1,131 / 2,821` (Top `40.1%`) | `signed_l2_C0.1` |
| `v2_wave2` | `60432284` | Wave 2 (`n=13`) | `0.836948` | `0.83834` | `+0.00139` | `1,101 / 2,823` (Top `39.0%`) | `signed_l2_C0.03` (`+63e-6` CV → `+60e-6` LB) |
| **`v3_wave3`** | `60438214` | Wave 3 (`n=20`) | **`0.837079`** | **`0.83848`** | **`+0.00140`** | **`1,023 / 2,838`** (Top `36.0%`) | `signed_l2_C0.03` (`+131e-6` CV → `+140e-6` LB, `+78` ranks!) |
