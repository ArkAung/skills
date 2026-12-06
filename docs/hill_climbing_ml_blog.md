# How do you know whether your machine-learning model is actually getting better?

On small tabular datasets, validation scores are easy to drive down on paper. Run enough feature ideas, tune hyperparameters long enough, or reshuffle cross-validation folds, and the local metric keeps falling. When that same pipeline meets unseen houses or a live competition test set, those apparent gains often disappear.

Over eight iterative cycles across two benchmarks, I built an automated experimental loop to find out what actually survives blind evaluation. One benchmark is the 2,930-home Ames Housing dataset ([De Cock, 2011](https://doi.org/10.1080/10691898.2011.11889627)), where I held out 586 homes completely untouched. The other is Kaggle's live [House Prices competition](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques), which gives 1,460 official training rows and grades blind predictions on 1,459 houses in `test.csv`.

Building a genetic ensemble breeder, running hundreds of Bradley-Terry pairwise duels, and orchestrating an eight-pillar swarm across a 24-vCPU host, a Google TPU v5e-1, and an NVIDIA L4 GPU just to price 1,459 midwestern homes is deliberate overkill. I wanted to stress-test whether automated tabular research can outthink manual fiddling, expose where mean metrics hide catastrophic errors, and force every bug out into the open on a live public leaderboard. The loop eventually took Kaggle error down from 0.12439 (Rank #1,590) to **0.11320 (Rank #193 of 4,629 teams, Top 4.2%)**, though the biggest single jump along the way came from catching my own leakage rather than inventing a fancier neural layer.

## Before trusting any score, lock the split

On 2,344 or 1,460 rows, changing the measurement tool can swing error faster than improving the model. Re-splitting cross-validation folds between experiments moves 5-fold RMSLE by roughly 0.0005, which dwarfs genuine feature gains. Worse still, letting scalers, target encoders, or gradient-boosting early stopping peek at outer validation folds paints a flatter residual curve that vanishes the second test data arrives.

Before writing Iteration 0 on the 2,930-home Ames Housing table, I put two safeguards in place:

1. A locked 20% holdout vault of 586 stratified homes, sealed off from feature selection, scaling, blending weights, and ranking decisions until the Ames study closed.
2. One immutable 5-fold stratified split written to `cv_folds.npy` via [`cv_and_ledger.py`](https://github.com/ArkAung/skills/blob/main/skills/hill-climb-ml-model/scripts/cv_and_ledger.py), guarded by an automated `KEEP` / `REVERT` acceptance gate (`min_delta = 1e-5` when at least 3 of 5 folds improve, or `strong_delta = 4e-4` in the arena runner with tight fold-variance control):

```python
min_delta, strong_delta = 1e-5, 4e-4
consistent = is_better(overall, self.best_score, min_delta) and folds_won >= 3
strong_low_var = is_better(overall, self.best_score, strong_delta) and (cv_std <= self.best_std + 5e-4)
decision = "KEEP" if (is_first or consistent or strong_low_var) else "REVERT"
```

Requiring at least 3 of 5 folds to beat the prior best stops a noisy feature trick that happens to flatten two outlier sales in one fold. When I added PCA components alongside Isolation Forest anomaly scores, aggregate CV dipped slightly, yet only 2 folds improved while cross-fold standard deviation jumped by +0.0020. The gate logged `REVERT` and discarded the features cleanly.

![Animation of 27 hill-climbing iterations showing KEEP breakthroughs vs REVERT dead-ends](./assets/anim_hill_climb.gif)

Watch the step-function envelope flatten across the 27 logged runs in `hill_climb_log.csv`. Long runs of gray `X` markers track 19 hypotheses rejected for fold instability, broken up by steep drops when target alignment, five core appraisal totals, oblivious CatBoost trees, and Huber stacking cleared the 3-of-5 fold bar.

Once the measurement rule was fixed, the natural first check was inspecting what the surviving baseline actually predicted on individual homes.

## Why a single RMSLE number hides terrible house predictions

Iteration 0 fit default LightGBM on raw dollar `SalePrice` and logged a 5-fold CV RMSLE of 0.1208 ($23,633 OOF dollar RMSE). At the summary level that looked respectable. Auditing the worst 5% of row errors immediately showed why an aggregate RMSLE hides broken economics at both ends of the market.

Three homes in the Ames training set became my reality checks from baseline trees all the way through genetic evolution:

| Ames property | Physical profile and actual price | Iter 0 raw LightGBM | Single CatBoost | Huber stacker | GA Regime-Gated Dual |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Row 584 (`BrkSide`) | 334 sq ft cottage, no basement, `OverallQual=1`, built 1946, no AC ($39,300) | $56,546 (+$17,246) | $44,644 | $47,399 | $40,345 (+$1,045) |
| Row 1413 (`OldTown`) | 2,358 sq ft, `OverallQual=8`, built 1872, no AC, no garage ($122,000) | $204,726 (+$82,726) | $148,597 | $140,076 | $140,491 (+$18,491) |
| Row 1112 (`Somerst`) | 2,640 sq ft + 2,036 sq ft basement, `OverallQual=9`, 2006 `Partial` ($405,749) | $478,160 (+$72,411) | $446,277 | $431,874 | $429,759 (+$24,010) |

On Row 584, a tiny 334-square-foot cottage that sold for $39,300, raw LightGBM missed by +$17,246. Squared dollar loss treats a $17,246 error on a starter cottage as trivial next to a $70,000 miss on a luxury home, even though +$17,246 is a 44% relative miss (+0.364 log error) under Kaggle's RMSLE metric. Training directly on `log1p(SalePrice)` in Iteration 1 aligned tree splits with percentage accuracy and cut fold-to-fold standard deviation nearly in half across 4 of 5 folds.

Row 1112 ($405,749, `Partial` new build) revealed a second tree blind spot: step-function splits overshoot when tall square footage intersects steep quality multipliers in sparse upper-tail neighborhoods (+$72,411 raw miss). Collapsing 25 noisy property ratios down to five domain sums (`TotalSF`, `TotalBath`, `HouseAge`, `RemodAge`, and `TotalPorchSF`) lowered error variance across 4 folds, and downstream ensembling pulled Row 1112 down to +$24,010.

Row 1413 ($122,000, built in 1872 in `OldTown` with `OverallQual = 8`, no central air, and no garage) refused to budge for any algorithm. Even the best genetic blend stayed at $140,491 ($415 worse than the Huber stacker at $140,076), leaving every model roughly $18,000 high. Structured tabular columns record an `OverallQual` of 8 and generous square footage, yet miss interior deterioration, layout quirks, or deferred maintenance on an 1872 frame house without air conditioning.

Seeing trees miss continuously priced diagonals on Row 1112 and small-home relative scaling on Row 584 raised the next question: how much error comes from every model sharing the same tree inductive bias?

## Why five model families beat one faster tree

Axis-aligned decision trees carve square footage and quality into flat rectangular plateaus. Linear models extend global size-to-price slopes smoothly across extreme square footages, while kernel methods weight local property proximity and Fourier neural networks capture smooth periodic price interactions across numerical bins.

To pit contrasting biases against each other on the exact same frozen 5-fold split, I trained 16 models across five architecture families:

- **Boosted and oblivious trees** (LightGBM, tuned XGBoost, HistGBDT, ExtraTrees, and symmetric oblivious trees in CatBoost via [Prokhorenkova et al., 2018](https://arxiv.org/abs/1706.09516)).
- **Regularized linear models** (Ridge, Lasso, ElasticNet, and Huber regression on fold-safe Yeo-Johnson + `RobustScaler` features).
- **Kernel machines** (RBF Support Vector Regression and degree-2 polynomial KernelRidge).
- **Periodic deep networks** (a PyTorch Tabular ResNet with learned Fourier numerical embeddings from [Gorishniy et al., 2022](https://arxiv.org/abs/2203.05556) in [`tabular_resnet_plr.py`](https://github.com/ArkAung/skills/blob/main/skills/hill-climb-ml-model/scripts/tabular_resnet_plr.py)).
- **Residual hybrids** (Huber or ElasticNet linear models generating inner 4-fold predictions so CatBoost or LightGBM fit strictly on linear residuals inside each training fold).

### Two CPU failures fixed before blending

Before running convex optimization over those 16 contenders on a 2-vCPU machine, two bugs nearly distorted the pool.

First, uncentered targets blew up boosted tree variants that decay or step relative to zero. A naive LightGBM DART run collapsed to 12.03 CV RMSLE (virtually predicting zero on a `log1p(SalePrice)` scale centered near 12.0) because stochastic tree dropout shrinks predictions toward zero faster than remaining trees rebuild the baseline price offset. Later on Kaggle, uncentered XGBoost with `objective="reg:pseudohubererror"` diverged even more dramatically: raw log-space predictions exploded to roughly 75,128 because small initial Hessians near 0 produced massive Newton leaf steps. Subtracting the training-fold mean `y_mu` before fitting (paired with `xgboost_dart_mode=True` or `base_score=0.0`) eliminated both failures cleanly:

```python
y_mu = float(y_log[tr_idx].mean())
model = lgb.LGBMRegressor(
    boosting_type="dart", xgboost_dart_mode=True, n_estimators=420, learning_rate=0.055, drop_rate=0.08
)
model.fit(X_tr, y_log[tr_idx] - y_mu)
oof_pred[va_idx] = model.predict(X_va) + y_mu
```

Second, feeding 43 raw string categorical columns into CatBoost with default settings triggered online 4-way categorical target-statistics hashing (`max_ctr_complexity=4`), burning nearly four minutes per 2-seed run on 2 vCPUs. Moving CatBoost onto the precomputed fold-safe Yeo-Johnson plus one-hot matrix cut runtime by over 10x and yielded my best standalone single model at 0.1130 CV RMSLE (0.11297 exact). When using native string combinations in later Kaggle cycles, capping `one_hot_max_size=12` and `max_ctr_complexity=2` kept 10-fold CPU training near 72 seconds:

```python
CatBoostRegressor(
    iterations=900, learning_rate=0.03, depth=5, subsample=0.80,
    rsm=0.50, one_hot_max_size=12, max_ctr_complexity=2, cat_features=cat_cols
)
```

### Why weaker standalone models carried top ensemble weight

With all 16 models trained on clean fold splits, [`ensemble_climb.py`](https://github.com/ArkAung/skills/blob/main/skills/hill-climb-ml-model/scripts/ensemble_climb.py) solved non-negative SLSQP weights across the contenders. The table below summarizes the 11 active and benchmark contenders from that 5-fold pool (five redundant linear/bagged runs received 0.0% weight and are omitted):

| Architecture and model | 5-fold CV RMSLE | OOF RMSE (USD) | SLSQP convex blend weight |
| :--- | :---: | :---: | :---: |
| Baseline LightGBM (raw dollar target) | 0.12077 | $23,633 | 0.0% |
| CatBoost (Oblivious 2-seed, best single) | 0.11297 | $23,631 | 21.7% |
| LightGBM (ExtraTrees randomized splits) | 0.11354 | $23,186 | 17.6% |
| LightGBM (Tuned 3-seed) | 0.11462 | $22,359 | 18.5% |
| XGBoost (Depthwise 2-seed) | 0.11536 | $24,320 | 0.0% |
| Residual Hybrid (ElasticNet + LightGBM) | 0.11616 | $27,591 | 0.0% |
| Residual Hybrid (Huber + CatBoost) | 0.11648 | $26,467 | 26.3% |
| Huber Linear (Robust) | 0.11653 | $26,484 | 0.0% |
| LightGBM (DART target-centered) | 0.11755 | $23,256 | 0.0% |
| PyTorch ResNet-PLR (Fourier embeddings) | 0.11994 | $24,635 | 6.3% |
| SVR (RBF kernel) | 0.12259 | $25,822 | 9.7% |

Notice two surprises in those numbers. Weak solo performers like RBF SVR (0.12259) and PyTorch ResNet-PLR (0.11994) took 9.7% and 6.3% of the blend, while XGBoost (0.11536) got zero. Residual correlation explains why: tuned LightGBM and LightGBM ExtraTrees share `r = 0.952` residual correlation and overlap heavily with XGBoost (`r > 0.90`), leaving little orthogonal error to cancel, whereas SVR (`r = 0.831`) and ResNet-PLR (`r = 0.850`) smooth axis-aligned staircase errors around extreme sizes.

Even more striking, SLSQP assigned its largest single allocation (**26.3%**) to the `Huber + CatBoost` residual hybrid despite its standalone RMSLE of 0.11648. Because it sits along Huber's global linear hyperplane (`r = 0.9999` with linear Huber) plus bounded tree adjustments on local categorical residuals, it behaves orthogonally to pure GBDTs (`r = 0.83` to `0.88`), anchoring size slopes without double-counting tree leaf bias. Switching the stacker objective from squared loss to an outlier-resistant Huber loss (`delta = 0.10`) pushed 5-fold CV down to **0.1106** (`0.11062`) and shaved Row 1112's predicted price from $446,277 to $431,874.

![OOF residual diversity heatmap and multi-family optimal convex blend weights](./assets/hill_climb_ensemble.png)

Panel A visualizes those residual correlation blocks directly: the tight dark-blue GBDT cluster in the upper left explains why XGBoost and HistGBDT add near-zero incremental diversity, while Panel B confirms how SLSQP distributes 42.3% of total mass outside pure trees onto Huber+CatBoost, SVR, and ResNet-PLR.

Static convex weights still impose one fundamental constraint: they force the same blend on Row 584's $39,300 cottage and Row 1112's $405,749 custom build. That observation prompted a direct follow-up question.

## What if the best ensemble depends on the house itself?

A linear slope prevents a modest cottage from overshooting above its sparse neighborhood floor, while flexible tree and Fourier interactions shine when grading custom two-story finishes and large basements. Rather than assuming one static recipe fits every price bracket, I built a genetic algorithm breeder in [`genetic_breed.py`](https://github.com/ArkAung/skills/blob/main/skills/hill-climb-ml-model/scripts/genetic_breed.py) to explore non-differentiable combination rules across six discrete modes:

1. **Arithmetic convex average**: standard weighted sum across models.
2. **Generalized power mean**: raising predictions to an evolved exponent `p` before averaging.
3. **USD-log interpolation**: convex mixing between dollar space (`expm1`) and log space (`log1p`).
4. **Trimmed consensus**: discarding the farthest outlier prediction per row before averaging.
5. **Regime-gated dual genome**: learning a smooth sigmoid gate over predicted price level that transitions continuously between an economy sub-genome and a luxury sub-genome.
6. **Uncertainty-gated blend**: shifting weight toward smooth linear models whenever inter-tree prediction variance spikes.

I evaluated the evolutionary search in two stages so nested cross-validation would stay honest. First, an unconstrained 40-generation discovery pass (`allowed_modes=[0, 1, 2, 3, 4, 5]`, Huber loss `delta = 0.12`) across full out-of-fold predictions revealed which rule family dominated cleanly:

![Animation of Genetic Algorithm population fitness and paradigm natural selection across 40 generations](./assets/anim_genetic_evolution.gif)

Wait for generations 10 through 25 in the animation above as `Trimmed Consensus` and `Regime-Gated Dual` pull away from static convex blending. When I then enforced strict nested 5-fold cross-validation (`32` generations, `pop_size = 50` inside each training fold only), allowing all six rules simultaneously overfit to `0.1110`, whereas locking evolution to the single Regime-Gated Dual species (`allowed_modes=[4]`) generalized out-of-fold to **0.1102** (`0.11023` CV RMSLE) and won 4 of 5 folds cleanly:

```python
for f in range(5):
  tr, va = folds != f, folds == f
  best_genome, _, _ = evolve_population(
      P_oof[tr], y_log[tr], tree_idx, lin_idx,
      allowed_modes=[4], use_huber_fitness=True, n_gen=32, pop_size=50, seed=42 + f
  )
  nested_oof[va] = eval_genome(best_genome, P_oof[va], tree_idx, lin_idx, cons_oof[va])
```

Inspecting the evolved genomes across all five folds reveals why Regime-Gated Dual worked. On every fold, the learned sigmoid transition converged between `log1p = 11.53` and `11.63` (around **$105,200**). Below $105,200, the economy sub-genome allocated roughly 63% combined weight to linear models and linear-residual hybrids (19.0% ElasticNet+LightGBM, 18.9% Huber+CatBoost, 9.9% ElasticNet, 9.1% Lasso, 6.1% Huber linear, plus 11.6% LightGBM ExtraTrees), cutting Row 584's cottage error from +$17,246 (baseline) and +$8,099 (Huber stacker) down to **+$1,045** ($40,345). Above $105,200, the luxury sub-genome shifted onto oblivious trees, neural networks, and kernels (21.8% CatBoost, 21.7% Huber+CatBoost, 11.2% PyTorch ResNet-PLR, 9.4% LightGBM, 7.9% LightGBM ExtraTrees, and 7.6% RBF SVR), pulling Row 1112 down to $429,759 (+$24,010).

## How do you compare models beyond one average score?

Dropping 5-fold CV from 0.11062 (Huber stacker) to 0.11023 (GA Regime-Gated Dual) is a 0.00039 RMSLE gain across 2,344 rows, which is small enough that two extreme sales could flip the winner. To measure whether one contender reliably beats another across sub-populations, [`elo_arena.py`](https://github.com/ArkAung/skills/blob/main/skills/hill-climb-ml-model/scripts/elo_arena.py) adapts Bradley-Terry ELO estimation from [LMSYS Chatbot Arena (Chiang et al., 2024)](https://arxiv.org/abs/2403.04132): we sample 300 random 50% slices across all 30 clean models and ensembles, score every `30 * 29 / 2 * 300 = 130,500` pairwise RMSLE duel, and compute order-invariant MLE ratings with 80 bootstrap resamples.

One statistical caveat matters here: drawing 300 50%-subsamples from the same 2,344 out-of-fold rows produces overlapping, correlated matches rather than 300 independent datasets. Paired subsampling therefore measures **dominance consistency across dataset slices**, not independent-sample significance, and stretches ELO separation (2,375 vs 2,190 for a 0.0004 RMSLE delta) while narrowing bootstrap confidence intervals.

| Arena rank | Contender | Family | ELO rating (95% CI) | Overall win rate | 5-fold CV RMSLE |
| :---: | :--- | :--- | :---: | :---: | :---: |
| 1 | GA-Evolved: Regime-Gated Dual | Genetic Evolved | 2,375 [2329, 2445] | 95.7% | 0.11023 |
| 2 | Apex Genetic Super-Ensemble | Super-Ensemble | 2,230 [2190, 2289] | 91.4% | 0.11061 |
| 3 | Stacker: Huber Robust | Stacker | 2,190 [2154, 2240] | 89.9% | 0.11062 |
| 7 | Ensemble: SLSQP Convex | Ensemble | 1,846 [1819, 1879] | 73.5% | 0.11183 |
| 13 | CatBoost (Oblivious 2-seed) | GBDT | 1,617 [1590, 1643] | 59.1% | 0.11297 |
| 27 | PyTorch ResNet-PLR | Deep Learning | 1,013 [978, 1044] | 17.5% | 0.11994 |
| 28 | Baseline LightGBM (raw) | Baseline | 969 [915, 1011] | 15.1% | 0.12077 |

![Bar-chart race animation of models climbing and falling in the ELO Model Duel Arena](./assets/anim_elo_arena.gif)

Watch `GA: Regime-Gated Dual` climb into the orange #1 bar over 300 slice duels, holding a 95.7% win rate overall: 77% head-to-head against the Huber stacker, 86% against Rank 2 (`Apex Genetic Super-Ensemble`), and 97% against [Caruana greedy](https://www.cs.cornell.edu/~caruana/ctp/ct.papers/caruana.icml04.icdm06long.pdf)/SLSQP blends. Breaking those slices down by price tier in [`elo_arena_leaderboard.png`](https://github.com/ArkAung/skills/blob/main/docs/assets/elo_arena_leaderboard.png) and [`elo_arena_duels.png`](https://github.com/ArkAung/skills/blob/main/docs/assets/elo_arena_duels.png) originally confirmed that the dual-genome advantage held inside economy, mid-market, and luxury subsets separately.

## Does the edge survive an untouched 586-home holdout?

When I finally opened the 20% holdout vault (586 homes never seen during feature selection, scaling, or GA evolution), every model's RMSLE jumped by roughly +0.018 compared with 5-fold CV because the stratified split placed two severe non-market records inside the holdout: a $12,789 distress sale and a 5,642-square-foot `Partial` sale that closed for $160,000.

The relative hierarchy still held across both all 586 holdout sales and the 584 normal-market homes:

| Untouched holdout slice | Baseline LightGBM | Single CatBoost | GA Regime-Gated Dual |
| :--- | :---: | :---: | :---: |
| All 586 holdout homes (RMSLE) | 0.13621 | 0.12912 | 0.12819 |
| All 586 holdout homes (RMSE USD) | $24,479 | $22,937 | $23,700 |
| 584 normal sales (excluding 2 outliers) | 0.11303 | 0.10457 | 0.10333 |

Notice an instructive tension in that table: on raw dollar RMSE across all 586 holdout homes, single CatBoost beat the GA champion ($22,937 vs $23,700) even while losing on RMSLE (0.12912 vs 0.12819). Optimizing log-space RMSLE intentionally trades slightly larger dollar variance on rare upper-tail mansions for tighter percentage calibration on smaller houses. On normal market sales, GA Regime-Gated Dual pushed RMSLE down to **0.10333**, lowered unseen MAE from $13,677 to $12,352, and reached a $7,445 median error (`R² = 0.9060`).

![Untouched test fit, error compression across every price decile D1 to D10, and dollar error distribution](./assets/hill_climb_diagnostics.png)

Predictions hug the diagonal closely up through $500,000 while shrinking the extreme error tails across deciles D1 and D10 relative to Baseline LightGBM. With local Ames validated, the next test was blind competition data I could neither inspect with targets nor clean offline with hindsight.

## What breaks when real competition data pushes back?

Kaggle's [House Prices competition](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) evaluates blind predictions on `1,459` unseen rows in `test.csv` trained only on `1,460` official rows in `train.csv`. Roughly 88 entries on the public leaderboard below `0.105` (down to `0.0000`) memorize leaked ground-truth Ames tables rather than modeling features, placing legitimate Top 10% near `0.11946` and Top 5% near `0.11648`.

Submission 1 (`v1`) followed common starter folklore by dropping the two `GrLivArea > 4000` partial-sale outliers under $300k (`Id 524` at $184,750 and `Id 1299` at $160,000) to leave `1,458` clean rows, then stacking 16 base models with `BayesianRidge`. It posted a seductive **0.10478** local CV and crashed to **0.12439** on Kaggle (Rank `#1,590`). Auditing `test.csv` feature distributions via [`oof_diagnostics.py`](https://github.com/ArkAung/skills/blob/main/skills/hill-climb-ml-model/scripts/oof_diagnostics.py) exposed four simultaneous bugs:

1. **Unbounded garage-year clipping**: Zero-imputing missing garages alongside a typo in `test.csv` (`GarageYrBlt = 2207`) threw 78 test rows against the `+8.0` Yeo-Johnson clipping ceiling.
2. **Frequency-dropped rare categories**: `OneHotEncoder(min_frequency=3)` collapsed rare commercial zoning (`MSZoning = C (all)`, 15 test rows), while global mode imputation corrupted zoning-specific `MSSubClass` and `Functional` defaults.
3. **Outer-fold early-stopping leakage**: Passing validation folds `(X_va, y_va)` into early stopping across 146-row folds yielded overly optimistic base-model OOF predictions feeding into the `BayesianRidge` stacker.
4. **Negative collinear stacker weights**: Fitting unconstrained `BayesianRidge` over strongly correlated (`r > 0.98`) predictions placed negative weights on some models, inflating `std(test_pred)` past `std(y_train)`.

Fixing all four errors on the `1,458`-row clean split (domain-specific NA rules, `boxcox1p(0.15)` protected by `IQR > 1e-6`, zero outer-fold early stopping, and non-negative convex GA blending) pushed honest CV up from leaky 0.10478 to **0.10699**, yet cut public LB error from `0.12439` down to **0.12121** (`+695` ranks to `#895` in `v2`).

### Extrapolation traps, Cycle 1's LB dip, and smooth tail guards (`v3` to `v8`)

Auditing `test.csv` extremes quickly explained why `v2` still leaked error on large sales: `test.csv` `Id = 2550` is a 5,095-square-foot `Partial` sale in `Edwards`, an exact twin of the two training outliers (`Id 524` and `Id 1299`) dropped in `1,458`-row runs. Linear and kernel models trained without those two rows extrapolated `Id = 2550` past `$953,000`, while trees anchored near `$575,000`. Restoring all 1,460 official rows (`v3 All-1460`, 0.11669 CV) pulled LB to **0.11959** (`#556`), and blending 55% All-1460 SLSQP with 30% `v2` GA Regime-Gated and diverse GBDTs/ResNet-PLR (`v3 Portfolio`) broke Top 10% at **0.11904** (`#494`).

Before designing Cycle 1, [`residual_archaeology.py`](https://github.com/ArkAung/skills/blob/main/skills/self-evolving-ml-scientist/scripts/residual_archaeology.py) verified adversarial covariate shift (`ROC-AUC = 0.5116`) and isolated where errors clustered: 1% of training rows drove 30.1% of MSE, `CentralAir = N` houses suffered 1.75x RMSE (`0.212`), `SaleCondition = Abnorml` carried `-0.0529` bias, and bottom/top deciles compressed toward the mean. Attacking those pockets in [`paradigm_spawner.py`](https://github.com/ArkAung/skills/blob/main/skills/self-evolving-ml-scientist/scripts/paradigm_spawner.py), Cycle 1 (`v4`) introduced four orthogonal modeling axes:

- **Multiplicative target decomposition**: training on `log(SalePrice / EffectiveSF)` reduced target standard deviation by 42% and eliminated tree upper ceilings.
- **Cauchy-IRLS spline regression**: smoothly reweighting high-leverage residuals inside fold-cleaned B-splines without throwing away tail rows.
- **Native-CTR ordered CatBoost**: capping combinatorial complexity at `max_ctr_complexity=2` to learn `Neighborhood` and `SaleCondition` interactions directly.
- **Bidirectional hybrids and Tukey trimean quantiles**: combining `0.25*Q25 + 0.50*Q50 + 0.25*Q75` quantile LightGBM with linear-then-tree residual chains.

Inside [`meta_coevolution.py`](https://github.com/ArkAung/skills/blob/main/skills/self-evolving-ml-scientist/scripts/meta_coevolution.py), those four new paradigms dropped honest All-1,460 CV from 0.11669 down to **0.11198**. Yet on Kaggle (`v4`), the leaderboard **slipped backward 22 spots behind `v3 Portfolio` to 0.11923 (`#516`)**. Logs stored in [`meta_memory.py`](https://github.com/ArkAung/skills/blob/main/skills/self-evolving-ml-scientist/scripts/meta_memory.py) traced the regression cleanly: unguarded fold-cleaned splines were still blowing up past `$1,033,943` on out-of-range test rows.

Cycle 2 (`v5`) fixed spline blowups with a smooth `tanh` deviation bound anchored to bounded trees:

```python
def soft_tail_guard(pred_unbounded: np.ndarray, pred_anchor: np.ndarray, max_dev: float = 0.25) -> np.ndarray:
  diff = np.asarray(pred_unbounded, dtype=float) - np.asarray(pred_anchor, dtype=float)
  scale = max(float(max_dev), 1e-6)
  return np.asarray(pred_anchor, dtype=float) + scale * np.tanh(diff / scale)
```

With `max_dev` tuned strictly inside each outer training fold, `soft_tail_guard` dropped spline CV from 0.1276 to 0.11155 and lifted `v5` past `v3 Portfolio` to **0.11895** (`#483`). Cycle 3 (`v6`: `0.10977` CV, **0.11884** LB `#471`), Cycle 4 (`v7` cross-pipeline partial-sale hedge: **0.11823** LB `#409`), and early Cycle 5 TPU/CPU evolution (`v8`: `0.10943` CV, **0.11810** LB `#389`) chipped away another 94 places. Progress then hit a wall: breaking past `0.118` required confronting why Cycle 6 stalled despite posting a `0.10442` local CV.

## How an audit reset Cycle 6 and sparked an eight-pillar frontier

On the surface, Cycle 6 (`v9`) looked like a breakthrough. Blending `3x10`-repeated TPU oblivious decision forests (`NODE` and `TabM-32H`), TPU `Spectral-ARD` kernels, `3x10` Cauchy splines, and semi-supervised CatBoost via [`tpu_swarm_scientist.py`](https://github.com/ArkAung/skills/blob/main/skills/self-evolving-ml-scientist/scripts/tpu_swarm_scientist.py) pushed CV down to `0.10442`, yet live Kaggle error moved only 0.00012 from **0.11810** (`#389`) to **0.11798** (`#387`).

Before scaling compute again, I audited why `0.10442` failed to translate to `test.csv`. Three subtle leaks had crept back into Cycle 6:

1. Averaging `3x10` cross-validation repeats masks single-split variance and lets greedy forward selection overfit the merged OOF matrix.
2. Optimizing `soft_tail_guard`'s radius across full OOF predictions leaked validation extreme residuals into the tail clamp.
3. Adding `IsPartialBig` (`GrLivArea > 4000` during `Partial` sale) over-specialized tree splits around `Id 524`, `Id 1299`, and `Test Id 2550`.

Cycle 7 rebuilt the entire pipeline from zero on **one immutable `folds_10` split**, banned `IsPartialBig`, enforced strictly inner-5-fold Stage-1 out-of-fold generation for every residual hybrid, moved forward pruning inside each outer fold, and tracked both **All-1,460** and **Norm-1,458** (excluding `Id 524` and `Id 1299`) side by side in [Live Swarm Monitor](https://arkaung.github.io/skills/#live).

On that strict zero-leak foundation, I orchestrated an **eight-pillar multi-backend architecture** across three specialized runtimes:

1. **Prior-Data Fitted Tabular Foundation (L4 GPU, [TabPFN v2, Hollmann et al., 2025](https://doi.org/10.1038/s41586-024-08328-6))**: Zero-shot in-context Bayesian transformer fits over 85 curated features, 111 elasticity features, clean-1458 subsets, neighborhood residuals, and multimodal text PLS projections. `Guard_TabPFN_v2_NeighResid` achieved **0.10644** All-1,460 CV (218s) with `r = 0.9167` residual correlation against GBDTs, while `TabPFN_v2_Multimodal_LLM` hit **0.10494** Norm-1,458 CV.
2. **Pretrained & Fine-Tuned LLMs over Synthetic Property Dossiers (L4 GPU)**: Every house was serialized into a structured natural-language appraisal dossier (`Location... Structure... Substructure... Extras & Sale`) and scored via **Qwen2.5-3B-Instruct** embeddings + Ridge (**0.13448** CV, `r = 0.785` correlation), **BGE-large** SVR (`r = 0.56`), and fine-tuned **DeBERTa-v3-base** SWA regression (**0.13627** guarded CV, `r = 0.651`).
3. **Tabular Deep Learning (`PyTabKit RealMLP-TD` & `TabM-D`, L4 GPU)**: Tuned piecewise-linear embeddings and batched rank-1 ensemble adapters reached **0.11301** guarded All-1,460 CV (`0.10814` Norm-1458 on elasticity targets).
4. **Graph & Retrieval Deep Architectures (`GATv2` & `RealTabR`, L4 GPU)**: A 2-layer inductive Comparable-Sales Graph Attention Network built per fold over `GrLivArea`, `TotalBsmtSF`, `GarageArea`, quality, age, neighborhood, and seasonal comps hit **0.11623** CV in `35.9s`, while CUDA attention retrieval `RealTabR` scored **0.11512** CV.
5. **Multi-Task Mixture-of-Experts & Grouped FT-Transformer (L4 GPU)**: A 6-expert Top-2 `Sparse_Hetero_SwitchMoE` predicting price, price-per-sqft, and quality-normalized residuals jointly scored **0.11203** CV (`r = 0.9013`), paired with an 8-group semantic Token-Transformer (**0.11675** CV).
6. **Vectorized Neural & Spectral Kernels (`jax.vmap` on TPU v5e-1)**: Composite Matern-3/2 + RBF + quadratic `Spectral-ARD` kernels reached **0.11239** CV (`3.3s` warm across 10 folds!), differentiable `NODE` Oblivious Forests reached **0.11434**, and 32-head `TabM` reached **0.11589**.
7. **24-vCPU Splines, Cauchy-IRLS & Semi-Supervised Conformal CatBoost**: Tail-guarded `Cauchy_PPSF_Lasso_v2` hit **0.11120** CV (`fold_std = 0.01486`) in 16s alongside conformal disagreement-weighted CatBoost (**0.11333** CV).
8. **Stage-2 Cross-Modal Residual Hybrids (L4 GPU, strictly inner-CV leak-free)**: Pairing `TabPFN v2` predictions with a second-stage CatBoost categorical residual corrector (`Hybrid_TabPFN_to_CB`) hit **0.10714** All-1,460 CV (`0.10530` Norm-1458) at just `r = 0.8848` residual correlation with pure GBDTs.

Before trusting any stacker, [`residual_archaeology.py`](https://github.com/ArkAung/skills/blob/main/skills/self-evolving-ml-scientist/scripts/residual_archaeology.py) re-profiled Cycle 7 errors (`adv_auc = 0.5106`, top 1% rows still driving 30.71% mse share, `SaleCondition = Abnorml` at 0.1908 RMSE, `CentralAir = N` at 0.1802) so we could inspect both regime hotspots and our audited C0-to-C8 convergence curve on one locked single-split yardstick.

![Residual archaeology error hotspots across price regimes alongside audited Cycles 0 to 8 convergence](./assets/residual_archaeology_and_paradigms.png)

Even after removing all Cycle 6 leaks, the single-split CV curve descends monotonically from C0 Baseline (`0.12399`), C1-C2 Hybrids (`0.11373`), C3 Semi-Sup (`0.11127`), C4 Kernels (`0.10977`), C5 TPU Arena (`0.10943`), and C6 Audited (`0.10790`) down to C7 Frontier (**0.10694**) and Cycle 8 Tri-Pillar (**0.10633**).

To see how all 57 healthy base contenders and 14 evolutionary/Bayesian meta-learners compare head-to-head across backends and accuracy-vs-diversity trade-offs, I ran a unified 71-model Bradley-Terry ELO Arena (`300` paired 50% subsamples = `745,500` total duels tracked via [`live_telemetry.py`](https://github.com/ArkAung/skills/blob/main/skills/self-evolving-ml-scientist/scripts/live_telemetry.py)):

![Top 18 Frontier base models across GPU L4, TPU v5e-1 & CPU alongside Top 15 71-Model Bradley-Terry ELO Finalists](./assets/tpu_swarm_arena.png)

Across orthogonal pillars, `Meta_Dirichlet_BMA` (a temperature-calibrated nested-CV Dirichlet Bayesian Model Average across all 16 pillars) reached **0.10694** All-1,460 CV (`0.10432` Norm-1,458, `std_ratio = 0.9992`) with **$185,933** on `Test Id = 2550`. Submitting it to Kaggle as `v10` (`submission_v10_frontier_all1460.csv`) immediately shattered our `0.11798` plateau by **478 basis points** (`-0.00478` RMSLE) to **0.11320 (Rank #193 of 4,629, Top 4.2%)**, jumping +194 spots in one submission.

### Cycle 8: Pillar-Hierarchical BMA, variance-inflation confirmation, and `v11` to `v13`

Could we push past `0.11320` locally at zero additional GPU cost? Auditing all 68 saved OOF arrays inside [`meta_memory.py`](https://github.com/ArkAung/skills/blob/main/skills/self-evolving-ml-scientist/scripts/meta_memory.py) uncovered two insights that defined Cycle 8:

- Flat softmax BMA double-counted multiple correlated TabPFN runs inside the same pillar, whereas a two-level **16-Pillar Hierarchical Gibbs BMA** (`C8_PillarHierBMA_a20`) beat `v10` on 7 of 10 All-1,460 folds (`0.10666` CV).
- Combining `0.45 * PillarHierBMA(a=0.20) + 0.35 * DecorGibbs(a=0.25, gamma=1.5) + 0.20 * Guard_TabPFN_v2_NeighResid` (`C8_TriPillar_All1460_Apex`) set our all-time zero-leakage All-1,460 CV record at **0.10633** and claimed **Rank #1 ELO (`2,848`, 96.62% win rate)** across the 71-model arena. Swapping the 20% anchor to `TabPFN_v2_Multimodal_LLM` (`C8_TriPillar_Multimodal_Apex`) set our all-time Norm-1,458 record at **0.10408** (`0.10669` All-1,460, `2,791` ELO).

![Pareto Frontier of CV RMSLE vs GBDT Residual Correlation, 2D MAP-Elites QD Archive, and Cycle 8 Tri-Pillar Meta Weights](./assets/pareto_evolution_dashboard.png)

On the left, pure-text LLMs (`LLM_Qwen25_PureText_Ridge`, `LLM_BGE_PureText_SVR`), `RealTabR`, `Hybrid_Fwd_Huber_CB`, `Hybrid_TabPFN_to_CB`, and `C8_TriPillar_All1460_Apex` trace out an unmistakable multi-backend Pareto frontier down to `r = 0.56` residual correlation, while the Cycle 8 apex blend retains diversity across `DecorGibbs`, TabPFN, Cross-Modal hybrids, CatBoost, PyTabKit, Splines, Semi-Supervised distillation, and TPU Spectral-ARD kernels.

![Pairwise Out-of-Fold Head-to-Head Win Rate (%) among Top 12 Arena Contenders](./assets/elo_arena_duels.png)

Notice in the duel matrix and in the Top-14 Subset ELO Race animation below how cleanly `C8_TriPillar_All1460_Apex` dominates head-to-head slice battles (`54.3%` over `C8_TriPillar_Multimodal_Apex`, `74.7%` over `C8_PillarHierBMA_a20`, `93.0%` over `Meta_Dirichlet_BMA`), yet notice the exact test-set reality check when we sent all three Cycle 8 blends (`v11`, `v12`, `v13`) to Kaggle:

![Animation of Top-14 Subset Frontier Arena ELO Race over 300 sliced duels](./assets/anim_frontier_swarm_elo.gif)

Submitting `C8_PillarHierBMA_a20` (`v11`) **regressed by +32 bps on Kaggle to 0.11352 (`#200`)** even though its CV was lower (`0.10666` vs `0.10694`)! Why? Grouping evenly by pillar accidentally handed **48.1%** combined weight to `Cross-Modal Residual Hybrid`, dominated by `Hybrid_TabPFN_to_CB` (`std_ratio = 1.0165`), the exact single model flagged by `oof_diagnostics.py` for variance inflation (`pred_std = 0.4059 > y_std = 0.3993`)! When Cycle 8 re-capped Cross-Modal weight back down to ~21.7% and mixed regularized `DecorGibbs` + `Guard_TabPFN_v2_NeighResid` in `v12` (`C8_TriPillar_All1460_Apex`), Kaggle LB snapped right back down by 30 bps to **0.11322 (`#194`)**, within two-hundred-thousandths of `v10`'s **0.11320 (`#193`)** champion (`v13` Multimodal posted **0.11337 / `#197`**).

| Kaggle submission | Pipeline and experiment focus | Audited CV RMSLE | Public LB RMSLE | Rank (of 4,629) |
| :--- | :--- | :---: | :---: | :---: |
| Sub 1 (`v1`) | 1,458 rows, early-stopped base leak into `BayesianRidge` + `GarageYrBlt` clip | `0.10478` (leaky) | `0.12439` | `#1,590` |
| Sub 2 (`v2`) | 1,458 rows, domain cleaning, `boxcox1p`, zero ES leak, GA Regime-Gated | `0.10699` (clean) | `0.12121` | `#895` |
| Sub 3 (`v3 All-1460`) | All 1,460 rows, centered PseudoHuber, SLSQP Convex ELO #1 | `0.11669` | `0.11959` | `#556` |
| Sub 4 (`v3 Portfolio`) | 55% All-1460 + 30% `v2` GA Regime-Gated + GBDT/ResNet-PLR | `0.11669` | `0.11904` | `#494` |
| Sub 5 (`v4 Cycle 1`) | Standalone 4-axis models (unguarded spline tail extrapolated past $1M) | `0.11198` | `0.11923` | `#516` |
| Sub 6 (`v5 Cycle 2`) | `soft_tail_guard` clean-slope (`0.11155`) + ResNet-PLR + Box-Cox | `0.11086` | `0.11895` | `#483` |
| Sub 7 (`v6 Cycle 3`) | Decoupled tail-guarded linear/kernel + `PPSF` cross-axis + Caruana | `0.10977` | `0.11884` | `#471` |
| Sub 8 (`v7 Grand Ens`) | `0.68 * v6 + 0.32 * v3 Portfolio` partial-sale hedge | `0.10977` | `0.11823` | `#409` |
| Sub 9 (`v8 Cycle 5`) | Early Cycle 5 evolutionary swarm + portfolio hedge | `0.10943` | `0.11810` | `#389` |
| Sub 10 (`v9 TPU Swarm`) | Cycle 6 `Elite_GA` over `3x10` TPU/CPU elites (audited single-split leak) | `0.10442` (`0.10790` audit) | `0.11798` | `#387` |
| Sub 11 (`v10 Frontier`) | **Cycle 7 `Meta_Dirichlet_BMA` across 68 zero-leak 8-pillar contenders** | **`0.10694`** | **`0.11320`** | **`#193`** |
| Sub 12 (`v11 C8 Pillar`) | Cycle 8 16-Pillar Hierarchical BMA (48.1% Cross-Modal variance inflation) | `0.10666` | `0.11352` | `#200` |
| Sub 13 (`v12 C8 Tri-Apex`) | Cycle 8 Tri-Pillar (`All1460=0.10633`, `2,848` ELO #1) | **`0.10633`** | `0.11322` | `#194` |
| Sub 14 (`v13 C8 Multi`) | Cycle 8 Tri-Pillar Multimodal (`Norm1458=0.10408` record, Qwen2.5+BGE) | `0.10669` | `0.11337` | `#197` |

![Live Kaggle House Prices public leaderboard progression across all 14 submissions from v1 to v13](./assets/kaggle_live_climb.png)

Plotting all 14 submissions side by side tells the whole story in one sweep: validation hygiene (`v1` to `v2`) dropped public LB from `0.12439` to `0.12121`, smooth tail guards and TPU kernels ground from `0.12121` to `0.11798`, and unifying TabPFN v2, LLMs, GNN/Retrieval, Switch-MoE, Spectral-ARD kernels, and Cross-Modal Hybrids under zero-leak Dirichlet BMA (`v10`) cut an additional 478 basis points to `0.11320` (`#193`), verified step by step in the replay animation below.

![Step-by-step replay of live Kaggle submissions across all 14 versions from 0.12439 to 0.11320](./assets/anim_kaggle_evolution.gif)

## When do GPUs and TPUs beat plain CPUs on cost and runtime?

Running trees, neural backbones, foundation models, and Cholesky kernels across Colab tiers poses an obvious engineering question: when does paying 5x to 13x more per hour for an accelerator actually reduce either compute cost or wall-clock time over a plain CPU VM?

To measure cleanly without noisy-neighbor drift, I froze one shared benchmark bundle (`bench_data.npz`, spanning our 1,460-row x 558-feature 10-fold Ames matrix, a 20,640-row x 24-feature 5-fold California Housing slice, and a 1,460 x 16 OOF grid) and timed all 10 core workloads back to back across four Colab runtimes (an `A100` request returned Colab backend `HTTP 503` during the window):

- **CPU High-RAM**: 8-vCPU `AMD EPYC 7B12`, 50.99 GB RAM at `0.26 CU/hr` (2.6 cents/hr at $0.10/CU).
- **GPU T4**: NVIDIA `Tesla T4` (14.56 GB VRAM) + 2 Xeon vCPUs at `1.32 CU/hr` (13.2 cents/hr, 5.1x CPU rate).
- **GPU L4**: NVIDIA `L4` (22.03 GB VRAM) + 12 Xeon vCPUs at `2.73 CU/hr` (27.3 cents/hr, 10.5x CPU rate).
- **TPU v5e-1**: 1 TPU v5e chip + bundled 24-vCPU `AMD EPYC 7B13` host at `3.43 CU/hr` (34.3 cents/hr, 13.2x CPU rate).

Each entry reports steady-state runtime (`steady_s`) and compute unit burn in milli-CU (`mCU`, where 1 mCU = 0.001 CU):

| Workload | CPU `0.26 CU/hr` | GPU T4 `1.32 CU/hr` | GPU L4 `2.73 CU/hr` | TPU v5e-1 `3.43 CU/hr` | Cost Winner | Speed Winner |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `XGBoost Small` (`1.46k x 558`, 10F) | 62.84s (`4.54 mCU`) | 27.26s (`2.31x`, `9.99 mCU`) | 16.72s (`3.76x`, `12.68 mCU`) | 39.32s (`1.60x`, `37.46 mCU`) | CPU (`4.54 mCU`) | GPU L4 (`16.72s`) |
| `CatBoost Small` (`1.46k x 558`, 10F) | 74.14s (`5.35 mCU`) | 129.85s (`0.57x`, `47.61 mCU`) | 84.84s (`0.87x`, `64.33 mCU`) | 32.15s (`2.31x`, `30.63 mCU`) | CPU (`5.35 mCU`) | TPU host (`32.15s`) |
| `XGBoost Medium` (`20.6k x 24`, 5F) | 9.93s (`0.72 mCU`) | 9.97s (`1.00x`, `3.66 mCU`) | 7.98s (`1.24x`, `6.05 mCU`) | 5.90s (`1.68x`, `5.62 mCU`) | CPU (`0.72 mCU`) | TPU host (`5.90s`) |
| `CatBoost Medium` (`20.6k x 24`, 5F) | 14.57s (`1.05 mCU`) | 62.81s (`0.23x`, `23.03 mCU`) | 41.93s (`0.35x`, `31.80 mCU`) | 9.57s (`1.52x`, `9.11 mCU`) | CPU (`1.05 mCU`) | TPU host (`9.57s`) |
| `PyTorch DCNv2 Small` (`1.46k x 558`, `bs=64`) | 51.41s (`3.71 mCU`) | 63.77s (`0.81x`, `23.38 mCU`) | 65.50s (`0.79x`, `49.67 mCU`) | `n/a` | CPU (`3.71 mCU`) | CPU (`51.41s`) |
| `PyTorch DCNv2 Med` (`20.6k x 24`, `bs=256`) | 75.03s (`5.42 mCU`) | 58.01s (`1.29x`, `21.27 mCU`) | 59.00s (`1.27x`, `44.74 mCU`) | `n/a` | CPU (`5.42 mCU`) | GPU T4 (`58.01s`) |
| `JAX NODE Forest` (128 trees, 10F) | 34.23s (`2.47 mCU`) | 9.38s (`3.65x`, `3.44 mCU`) | 5.80s (`5.91x`, `4.40 mCU`) | 7.04s (`4.86x`, `6.71 mCU`) | CPU (`2.47 mCU`) | GPU L4 (`5.80s`) |
| `JAX TabM-16H SWA` (`1.46k x 558`, 10F) | 238.28s (`17.21 mCU`) | 35.82s (`6.65x`, `13.14 mCU`) | 38.84s (`6.13x`, `29.45 mCU`) | 22.98s (`10.37x`, `21.89 mCU`) | GPU T4 (`13.14 mCU`) | TPU v5e-1 (`22.98s`) |
| `JAX Spectral-ARD` (`1314x1314` Chol, 10F) | 180.94s (`13.07 mCU`) | 13.14s (`13.77x`, `4.82 mCU`) | 6.25s (`28.95x`, `4.74 mCU`) | 1.66s (`108.76x`, `1.59 mCU`) | TPU v5e-1 (`1.59 mCU`) | TPU v5e-1 (`1.66s`) |
| `JAX MAP-Elites QD` (50g x 128pop, 10F) | 5.45s (`0.39 mCU`) | 6.41s (`0.85x`, `2.35 mCU`) | 4.28s (`1.27x`, `3.24 mCU`) | 3.80s (`1.44x`, `3.62 mCU`) | CPU (`0.39 mCU`) | TPU v5e-1 (`3.80s`) |

CPU `JAX Spectral-ARD` timed two warm folds (18.09s per fold plus 2.05s XLA compile) and scaled linearly to 10 folds (180.94s), while all three accelerators executed all 10 folds end to end (`0.128414` to `0.128416` CV).

![CPU vs GPU T4 vs GPU L4 vs TPU v5e-1 runtime and compute cost benchmark across 10 ML workloads](./assets/compute_cost_benchmark.png)

Four practical routing rules emerged from those suite totals:

1. **Sub-25k GBDTs and small-batch PyTorch belong on CPU**: The 8-vCPU EPYC box won cost on all four GBDT suites (`11.66 mCU` total in `161.49s`), while T4 (`84.29 mCU`, `229.89s`) and L4 (`114.87 mCU`, `151.47s`) burned 7.2x to 9.9x more CU. CUDA tree-building overhead actually made CatBoost slower on T4 (129.85s) and L4 (84.84s) than plain CPU (74.14s).
2. **GPU T4 is the cheapest runtime for vectorized JAX swarms**: Across the 4-model JAX swarm (`NODE + TabM-16H + Spectral-ARD + MAP-Elites`), T4 finished in `64.76s` (`76.83s` cold) for `23.74 mCU`, beating CPU (`458.90s`, `33.14 mCU`) on both runtime (7.1x faster) and cost (28% cheaper).
3. **TPU v5e-1 dominates dense Cholesky solves and dual CPU+XLA throughput**: After 30.50s of initial XLA compilation, TPU v5e-1 finished 10 folds of `1,314 x 1,314` `Spectral-ARD` Cholesky in `1.66s` (108.8x faster and 8.2x cheaper than CPU at `1.59 mCU`), ran the full 4-model JAX suite in `35.48s` (12.9x faster at identical cost to CPU), and offered its bundled 24-vCPU host free alongside JAX execution to finish all 20 CPU spline and CatBoost models in parallel.
4. **GPU L4 earns its keep on 22 GB foundation/LLM workloads**: While its `2.73 CU/hr` price made L4 suboptimal for simple GBDTs, 22.03 GB VRAM was non-negotiable for hosting `TabPFN v2`, fine-tuning `DeBERTa-v3`, extracting `Qwen2.5-3B` embeddings, and building `Stage-2 Cross-Modal Hybrids` that dropped Kaggle error by nearly 500 basis points.

## What survived contact with blind reality

Running eight iterations across local holdout vaults, a 71-model ELO arena, 4 hardware tiers, and 14 live Kaggle submissions taught me three durable rules about automated tabular modeling.

First, measurement leaks hurt more than weak model classes. Catching outer-fold early stopping in `v1` moved Kaggle error by `-0.00318` (`0.12439` to `0.12121`), and removing Cycle 6's `3x10` + global tail-guard optimism before unleashing Cycle 7's eight-pillar architecture dropped live LB another `-0.00478` (`0.11798` to `0.11320`, Rank `#193`). Conversely, letting `Cross-Modal Hybrid` variance (`std_ratio = 1.0165`) creep up in `v11` immediately penalized LB by `+0.00032` (`0.11352`), validating automated `oof_diagnostics.py` variance gates.

Second, genuine architectural orthogonality compounds only when bounded cleanly. In-context Bayesian priors (`TabPFN v2`), pure-text LLM embeddings (`Qwen2.5-3B + BGE-large`), comparable-sales attention (`GATv2` / `RealTabR`), Switch-MoE, TPU `Spectral-ARD` kernels, Cauchy B-splines, and Stage-2 residual hybrids each carried distinct failure modes whose weighted Dirichlet average beat every solo contender across almost every slice.

Third, automated scripts do not replace looking at the actual rows you failed to clean before training began, and the single typo I still find funniest after eight cycles of GPU swarms, TPU kernels, and Bradley-Terry duels is a house in `test.csv` (`Id 2593`) whose `GarageYrBlt` says `2207`.

---

### Code and reproducibility

Install the open-source skills plugin with `agy plugin install https://github.com/ArkAung/skills.git` or inspect the exact scripts in [`github.com/ArkAung/skills`](https://github.com/ArkAung/skills):

```bash
agy plugin install https://github.com/ArkAung/skills.git
```

- **Local hill-climbing & ELO suite (`hill-climb-ml-model`)**: [`cv_and_ledger.py`](https://github.com/ArkAung/skills/blob/main/skills/hill-climb-ml-model/scripts/cv_and_ledger.py), [`tabular_resnet_plr.py`](https://github.com/ArkAung/skills/blob/main/skills/hill-climb-ml-model/scripts/tabular_resnet_plr.py), [`ensemble_climb.py`](https://github.com/ArkAung/skills/blob/main/skills/hill-climb-ml-model/scripts/ensemble_climb.py), [`genetic_breed.py`](https://github.com/ArkAung/skills/blob/main/skills/hill-climb-ml-model/scripts/genetic_breed.py), [`elo_arena.py`](https://github.com/ArkAung/skills/blob/main/skills/hill-climb-ml-model/scripts/elo_arena.py), [`oof_diagnostics.py`](https://github.com/ArkAung/skills/blob/main/skills/hill-climb-ml-model/scripts/oof_diagnostics.py).
- **Self-evolving multi-backend frontier (`self-evolving-ml-scientist`)**: [`residual_archaeology.py`](https://github.com/ArkAung/skills/blob/main/skills/self-evolving-ml-scientist/scripts/residual_archaeology.py), [`paradigm_spawner.py`](https://github.com/ArkAung/skills/blob/main/skills/self-evolving-ml-scientist/scripts/paradigm_spawner.py), [`meta_coevolution.py`](https://github.com/ArkAung/skills/blob/main/skills/self-evolving-ml-scientist/scripts/meta_coevolution.py), [`meta_memory.py`](https://github.com/ArkAung/skills/blob/main/skills/self-evolving-ml-scientist/scripts/meta_memory.py), [`tpu_swarm_scientist.py`](https://github.com/ArkAung/skills/blob/main/skills/self-evolving-ml-scientist/scripts/tpu_swarm_scientist.py), [`live_telemetry.py`](https://github.com/ArkAung/skills/blob/main/skills/self-evolving-ml-scientist/scripts/live_telemetry.py).
