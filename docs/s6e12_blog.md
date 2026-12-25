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

- **Wave 1 (Active): Exact-Value Additive and Shallow GBDT Army**: Full-batch GPU L-BFGS `GAM-1D` staircase lookup, residual-screened top-100 pairwise `GA2M`, external 5,000-row HR Parzen-RBF density priors, and seven diverse [LightGBM](https://github.com/microsoft/LightGBM), [XGBoost](https://github.com/dmlc/xgboost), and [CatBoost](https://github.com/catboost/catboost) models (including GAM-warmstarted boosting and exact-value string categoricals).
- **Wave 2: Deep Tabular Neural Swarm**: Swap-noise Tabular Denoising Autoencoder over all `999,556` unlabeled rows, `HALNet-v2` hierarchical token lookup with SwiGLU highways, [TabM](https://arxiv.org/abs/2410.24210) (`K=32` BatchEnsemble), and [RealMLP](https://arxiv.org/abs/2407.04491) with periodic numeric embeddings.
- **Wave 3: Generative-Inversion Swarm**: Directly estimate `P(x_1, ..., x_39 | y)` across my `39`-field tokenizer using three orthogonal sequence biases: order-agnostic target-first `GenTF` (`K=32` column permutations), bidirectional leave-one-field-out `BiDir-MLM-LLR`, non-attention parallel `AdaCausalMixer-10Ord`, and dual-order `RecGen-GRU`. Each model exports individual per-token log-likelihood ratios for downstream fusion.
- **Wave 4: Closed-Loop RSI Evolution and 10-Fold Retrain**: Leave-one-family-out ablation, 40-generation by 64-genome evolutionary meta-weight search, Risk-Conditional Mixture-of-Experts stacking, and 10-fold retraining of the strongest orthogonal champions.

I track live model scores, Elo tournament standings, compute-cost benchmarks, and Kaggle submissions on the [S6E12 Live Dashboard](./s6e12_live.html). Full tables sit in the [S6E12 Experiment Log](./s6e12_log.html).
