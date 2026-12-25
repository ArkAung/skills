# Predicting Employee Attrition in Playground S6E12: Inverting a Synthetic Token Generator

[Kaggle Playground Series S6E12](https://www.kaggle.com/competitions/playground-series-s6e12) asks a simple question: given 27 tabular features describing an employee (`699,689` training rows, `299,867` test rows, zero missing values, `17.79%` attrition), estimate the probability that the employee leaves, scored by ROC AUC. The dataset was synthesized from the [Employee Attrition and HR Analytics 2026 dataset](https://www.kaggle.com/datasets/uditjain13/employee-attrition-and-hr-analytics-2026) (`5,000` original rows, all 27 feature columns matched).

Most participants treat this as a standard gradient-boosted tree race. When I audited the raw features before fitting a single tree, I found two sharp structural fingerprints that explain why naive models leave signal on the table.

## 1. The Generator Fingerprint Inside the Numbers

I ran a column-by-column granularity audit under strict 5-fold `StratifiedKFold(random_state=42)` validation. Two patterns stood out right away:

![Playground S6E12 Generator Fingerprints](./assets/s6e12_eda_staircase.png)

### Integer Staircase Jumps on Every One-Decimal Column

In real survey data, moving from a burnout score of `4.9` to `5.0` should behave almost identically to moving from `4.0` to `4.1`. In S6E12, it does not. When I compared the mean attrition change across exact `.9 -> .0` boundaries against the mean `0.1` step inside each integer interval, every one-decimal feature exhibited a discrete jump:

| Feature | `.9 -> .0` Jump | Inner `0.1` Step | Boundary / Inner Ratio |
| :--- | ---: | ---: | ---: |
| `perceived_ai_job_risk` | `+0.02556` | `-0.00026` | **`97.9x`** |
| `years_since_promotion` | `+0.03160` | `+0.00047` | **`67.2x`** |
| `last_review_score` | `-0.02910` | `-0.00092` | **`31.6x`** |
| `work_life_balance_score` | `-0.05213` | `-0.00474` | **`11.0x`** |
| `burnout_score` | `+0.04717` | `+0.00554` | **`8.5x`** |
| `salary_hike_pct` | `-0.01115` | `-0.00139` | **`8.1x`** |

I see this as the signature of a generator that writes numbers as text tokens (`"4"`, `"."`, `"9"`): the integer token carries most of the log-odds step while the decimal token tweaks the rate inside that integer bucket.

### Three-Digit Token Chunking on `monthly_income`

I tested six target-encoding keys on `monthly_income` (`5,446` distinct values in train, `251` unseen in test). The exact same tokenization signature appeared:

| Encoding Key | 5-Fold OOF TE ROC AUC | Delta vs Raw Value |
| :--- | ---: | ---: |
| Raw exact value | `0.540199` | baseline |
| Rounded to `500` | `0.540317` | `+0.000118` |
| Rounded to `100` | `0.541938` | `+0.001739` |
| First `2` digits | `0.542141` | `+0.001942` |
| **First `3` digits (`prefix3`)** | **`0.543744`** | **`+0.003545`** |

Splitting the integer string after character position `3` (`6472 -> "647" + "2"`, `12345 -> "123" + "45"`) beat both raw exact matching and round-number binning by more than `0.0018` ROC AUC on a single column. Based on those two audits, I built a compact `39`-field tokenizer (`global_vocab = 1,565`) that separates every one-decimal score into `(int, dec)` tokens and splits `monthly_income` into `(prefix3, tail)`.

## 2. Validation Discipline and Zero Public-LB Probing

On December 25, 2026, the public leaderboard `#1` sits at `0.84610` (`2,814` teams), roughly `0.008` above clean nested CV stacks (`~0.838`). Because S6E12 scores only 20% of the test set publicly and evaluates final standings on the remaining 80% private split, I refused to copy third-party submission blends or fit label posteriors to public LB feedback. Every experiment in this campaign follows three fixed invariants:

1. **Canonical Level-1 Split**: Every model trains on exact `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` (`y = 1` for `attrition == "Yes"`), with strictly nested inner-5-fold target encoding inside each training fold.
2. **Independent Outer Stacking CV**: Every stacker, hill-climber, and Mixture-of-Experts router is scored on an independent outer `StratifiedKFold(n_splits=5, shuffle=True, random_state=7)` so selection optimism stays zero.
3. **Log-Odds Storage Contract**: Every model saves `float32` logit vectors (`699,689` OOF rows, `299,867` test rows) checked for finiteness, variance bounds, and train/test mean alignment before entering the arena.

## 3. Four-Wave Evolutionary Plan

Rather than looping on one tree library, I structured the run around four genuinely different modeling families on a Colab Tesla T4 GPU:

- **Wave 1 (Complete): Exact-Value Additive and Shallow GBDT Army**: Full-batch GPU L-BFGS `GAM-1D` staircase lookup, residual-screened `GA2M-25p`, and five GPU-native [XGBoost](https://github.com/dmlc/xgboost) and [CatBoost](https://github.com/catboost/catboost) models (including GAM-warmstarted boosting and exact-value string categoricals). CPU [LightGBM](https://github.com/microsoft/LightGBM) exceeded 190 seconds on Fold 0 alone on the 2-vCPU runtime and was cut cleanly.
- **Wave 2 (Running): Deep Tabular Neural Swarm**: Swap-noise Tabular Denoising Autoencoder over all `999,556` unlabeled rows, `HALNet-v2` hierarchical token lookup with SwiGLU highways, [TabM](https://arxiv.org/abs/2410.24210) (`K=32` BatchEnsemble), [RealMLP](https://arxiv.org/abs/2407.04491) with periodic numeric embeddings, `DCNv2-Token`, and `SwiGLU-TabMoE`.
- **Wave 3: Generative-Inversion Swarm**: Directly estimate `P(x_1, ..., x_39 | y)` across my `39`-field tokenizer using three orthogonal sequence biases: order-agnostic target-first `GenTF` (`K=32` column permutations), bidirectional leave-one-field-out `BiDir-MLM-LLR`, non-attention parallel `AdaCausalMixer-10Ord`, and dual-order `RecGen-GRU`. Each model exports individual per-token log-likelihood ratios for downstream fusion.
- **Wave 4: Closed-Loop RSI Evolution and 10-Fold Retrain**: Leave-one-family-out ablation, 40-generation by 64-genome evolutionary meta-weight search, Risk-Conditional Mixture-of-Experts stacking, and 10-fold retraining of the strongest orthogonal champions.

## 4. Wave 1 Results and First Kaggle Submission

My first pass produced a clear lesson on regularization. Adding 20,000 raw pairwise exact-token parameters on top of `GAM-1D` (`ga2m_res_25p`) dropped CV from `0.834726` to `0.833677` (`-0.001049`). By contrast, shallow GPU trees and CatBoost's online ordered statistics on exact string tokens surged ahead:

| Model | Family | 5-Fold OOF AUC | Elo (12 Slices) | Train Time |
| :--- | :--- | ---: | ---: | ---: |
| **`xgb_lossguide_l6`** | `gbdt_xgb` | **`0.836478`** | **`1747.6`** | `159.9s` |
| **`cb_oblivious_d4_gpu`** | `gbdt_catboost` | **`0.836427`** | **`1720.9`** | `281.7s` |
| `xgb_d3_gam_start` | `gam_gbdt` | `0.835835` | `1546.4` | `155.4s` |
| `xgb_d2_add_gam` | `gam_gbdt` | `0.835827` | `1519.5` | `166.8s` |
| `cb_oblivious_d6_gam_gpu` | `gam_gbdt` | `0.835714` | `1462.2` | `120.7s` |
| `gam_1d_exact` | `additive_gam` | `0.834726` | `1305.8` | `37.5s` |
| `ga2m_res_25p` | `additive_gam` | `0.833677` | `1197.6` | `~60s` |

Two practical findings stood out. First, freeing CatBoost from CPU-side `AUC` checks (period 5) and capping `max_ctr_complexity=1` with native GPU `Logloss` cut runtime from over 8 minutes per fold to `52-63s` while landing second overall. Second, `xgb_lossguide_l6` and `cb_oblivious_d4_gpu` both beat GAM-warmstarted trees (`+0.0006` AUC), showing that freezing a rigid 1D additive margin early prevents trees from reshaping borderline bins jointly.

When I stacked all 7 Wave 1 models on the independent outer `seed=7` split, `signed_l2_C0.1` hit **`0.836885`** (`+0.000407` above `xgb_lossguide_l6` alone, with weights led by `cb_oblivious_d4_gpu` `+0.647`, `xgb_lossguide_l6` `+0.554`, `cb_oblivious_d6_gam_gpu` `+0.323`, and `xgb_d3_gam_start` `+0.202`). Submitting `sub_v1_wave1.csv` (`ref=60431290`, `299,867` rows) scored **`0.83828` Public LB**, placing **`#1,131 / 2,821` (Top `40.1%`)** on submission #1 with zero neural or generative models yet.

![Playground S6E12 Multi-Paradigm Arena](./assets/s6e12_pareto_elo_arena.png)

My outer-nested stack sits ahead of both solo GPU trees on CV, and the first public leaderboard jump tracked that CV gap closely:

![Playground S6E12 CV vs Kaggle Public LB](./assets/s6e12_kaggle_climb.png)

### Hardware Cost-Performance Benchmark

I ran the exact same ResNet-token micro-benchmark on both CPU and Tesla T4 inside the Colab runtime:

| Backend | Device | Throughput (rows/s) | Est. Cost (mCU / 5-ep fold) | Speedup |
| :--- | :--- | ---: | ---: | ---: |
| `torch_cuda` | Tesla T4 | **`1,676,427`** | `0.72` | **`46.7x`** |
| `torch_cpu` | 2-vCPU Xeon | `35,886` | `0.12` | `1.0x` |

![Playground S6E12 Hardware Cost-Performance Benchmark](./assets/s6e12_compute_cost_benchmark.png)

## 5. Wave 2: Rescuing Deep Tabular Embeddings and Climbing the LB

My first attempt at Wave 2 produced a stark lesson. Every architecture that looked up raw exact-value embeddings (`emb_ex`, which covers all `5,446` distinct `monthly_income` values and every exact decimal) collapsed on Fold 0 when trained with low weight decay and averaged over its last 3 epochs: `dcnv2_token_gpu` fell to `0.776399`, `tabm_token_k32` to `0.790958` (`133.9s/fold`), and `halnet_v2_hier` to `0.798052`. Meanwhile, the two models without `emb_ex` (`dae_probe_mlp` and `realmlp_token_plr`) held up at `0.8315` and `0.8289`.

I stopped the run immediately and made three targeted fixes: decoupled strong weight decay (`0.15` on exact-value tables, `0.02` on decomposed token tables, `0.01` on dense layers), per-epoch validation-AUC checkpointing with early stopping (`patience=3`), and `K=16` BatchEnsemble heads on `TabM`. Every single model jumped sharply and finished all 5 folds in `619.6s` total:

| Model | Family | Wave 2A (F0) | Wave 2B (F0) | 5-Fold Pooled OOF | Mean Fold AUC | Elo |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **`dae_probe_mlp`** | `neural_dae` | `0.831475` | `0.835242` | **`0.835298`** | `0.835530` | **`1591.0`** |
| **`realmlp_token_plr`** | `neural_realmlp` | `0.828946` | **`0.835639`** | **`0.835077`** | **`0.835684`** | **`1590.4`** |
| `tabm_token_k32` | `neural_tabm` | `0.790958` | `0.835395` | `0.834676` | `0.835177` | `1489.3` |
| `dcnv2_token_gpu` | `neural_dcnv2` | `0.776399` | `0.834968` | `0.834277` | `0.834879` | `1308.9` |
| `swiglu_tab_moe_gpu` | `neural_moe` | *(stopped)* | `0.834970` | `0.834173` | `0.834604` | `1240+` |
| `halnet_v2_hier` | `neural_halnet` | `0.798052` | `0.834718` | `0.833814` | `0.834763` | `1200+` |

Even with strong weight decay, the two models that omit raw exact-value embedding tables still topped the neural family, confirming that the `39`-field decomposed tokenizer plus nested target encoding carries cleaner generalization than raw ID lookups.

Stacking all `13` Wave 1 and Wave 2 models on the independent outer `seed=7` split pushed `signed_l2_C0.03` to **`0.836948`** (`+63.0e-6` over `v1_wave1`, `+469.5e-6` over `xgb_lossguide_l6`). Submitting `sub_v2_wave2.csv` (`ref=60432284`) scored **`0.83834` Public LB** (`+60e-6`), moving from **`#1,131` to `#1,101 / 2,823` (Top `39.0%`)**. Local CV gain (`+63e-6`) translated almost one-for-one to the public leaderboard (`+60e-6`).

I track live model scores, Elo tournament standings, compute-cost benchmarks, and Kaggle submissions on the [S6E12 Live Dashboard](./s6e12_live.html). Full tables sit in the [S6E12 Experiment Log](./s6e12_log.html).
