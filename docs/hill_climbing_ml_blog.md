# Breeding ensembles and staging 130,500 ELO duels to price 2,344 houses

Building a six-paradigm genetic algorithm, training a Fourier-embedded neural network, and staging 130,500 Bradley-Terry duels just to predict house prices in Ames, Iowa is absurd overkill. On a 2,344-row dataset, a default CatBoost script finishes in ten seconds and gets you most of the way there.

I built the heavy machinery anyway because small, noisy tabular datasets expose every mistake a model-selection loop can make. A 15-minute run on a 2-vCPU Colab machine lets you watch folds overfit in real time, inspect individual $80,000 misses by hand, and verify whether a new meta-learner survives both a locked holdout vault and live submissions on the [Kaggle House Prices competition](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques).

Along the way, my loop hit four subtle failures that aggregate cross-validation hides: an uncentered tree dropout collapse to 12.03 RMSLE, a 4-minute categorical hashing stall on CPU, an early-stopped linear stacker that scored 0.1048 on local folds before sinking to 0.1244 on Kaggle, and unconstrained linear splines extrapolating past $1M on a 5,095-square-foot partial sale. Tracking down each failure turned a one-off tuning script into a self-reinforcing research loop packaged in [`ArkAung/skills`](https://github.com/ArkAung/skills).

## Locking the holdout vault and automating reversals

On 2,344 training homes, re-splitting folds between runs buys you 0.0005 RMSLE out of thin air. So before fitting Iteration 0 on the 2,930-home Ames Housing table, I carved off a stratified 20% vault (586 homes) and blocked every feature check, scaling transform, ensemble search, and ELO duel from reading it until the end.

The remaining 2,344 homes went into one locked 5-fold stratified split persisted at `cv_folds.npy` using [`cv_and_ledger.py`](https://github.com/ArkAung/skills/blob/main/skills/hill-climb-ml-model/scripts/cv_and_ledger.py). Every hypothesis had to clear a two-condition `KEEP` gate in code before modifying the active feature set:

```python
consistent = is_better(overall, self.best_score, self.min_delta) and folds_won >= 3
strong_low_var = is_better(overall, self.best_score, self.strong_delta) and (cv_std <= self.best_std + 5e-4)
decision = "KEEP" if (is_first or consistent or strong_low_var) else "REVERT"
```

When PCA plus Isolation Forest lowered mean 5-fold RMSLE while only winning 2 of 5 folds and pushing fold standard deviation up by +0.0020, the gate logged `REVERT` automatically and deleted those features from the pipeline.

## Twenty-seven iterations and three houses that kept breaking

Across 27 logged hypotheses in `hill_climb_log.csv`, 19 failed the gate.

![Animation of 27 hill-climbing iterations showing KEEP breakthroughs vs REVERT dead-ends](./assets/anim_hill_climb.gif)

Watch the step-function envelope in the animation above: long runs of gray X markers sit flat where feature ideas improved mean error slightly at the cost of fold instability, punctuated by sharp drops when target alignment, five core appraisal sums, CatBoost, and Huber stacking cleared the 3-of-5 fold bar.

Iteration 0 fit default LightGBM directly on raw dollar `SalePrice` and logged 0.1208 CV RMSLE. Pulling the worst 5% of out-of-fold misses revealed two skewed failure modes that guided the rest of the project, visible in three real houses I tracked from start to finish:

| Ames house | Physical specs and actual `SalePrice` | Iter 0 raw LightGBM | CatBoost (single) | Huber stacker | GA Regime-Gated Dual |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Row 584 (`BrkSide`) | 334 sq ft, zero basement, `OverallQual=1`, built 1946, no AC: $39,300 | $56,546 (+$17,246) | $44,644 | $47,399 | $40,345 (+$1,045) |
| Row 1413 (`OldTown`) | 2,358 sq ft, `OverallQual=8`, built 1872, no AC, `RM` zoning: $122,000 | $204,726 (+$82,726) | $148,597 | $140,076 | $140,491 |
| Row 1112 (`Somerst`) | 2,640 sq ft + 2,036 sq ft basement, `OverallQual=9`, 2006 `Partial`: $405,749 | $478,160 (+$72,411) | $446,277 | $431,874 | $429,759 (+$24,010) |

On Row 584, squared dollar loss barely reacted to a $17,246 overshoot on a 334-square-foot cottage, even though that miss equals +0.364 log error. Switching the training target to `log1p(SalePrice)` in Iteration 1 cut fold-to-fold standard deviation nearly in half across 4 of 5 folds. Dumping 25 correlated property ratios into Iteration 2 pushed error backward, so I stripped back to five appraisal totals (`TotalSF`, `TotalBath`, `HouseAge`, `RemodAge`, and `TotalPorchSF`) and recovered the win on 4 of 5 folds.

## Adding linear, kernel, and Fourier networks to fix tree staircases

Once feature iterations stalled on LightGBM, I trained 16 distinct model families on the same locked 5-fold split to see which architectures disagreed on Row 1413's antique footprint and Row 1112's luxury build.

Symmetric oblivious-tree boosting via CatBoost ([Prokhorenkova et al., 2018](https://arxiv.org/abs/1706.09516)) emerged as the strongest single model at 0.1130 CV RMSLE. Regularized Huber regression landed close behind using pure hyperplanes on fold-safe Yeo-Johnson and `RobustScaler` features, while a 2-block PyTorch Tabular ResNet using Periodic/Fourier numerical embeddings from [Gorishniy et al. (2022)](https://arxiv.org/abs/2203.05556) ([`tabular_resnet_plr.py`](https://github.com/ArkAung/skills/blob/main/skills/hill-climb-ml-model/scripts/tabular_resnet_plr.py)) learned smooth continuous thresholds without tree staircases. I also trained two two-stage residual hybrids that fit a smooth Huber or ElasticNet baseline on inner 4-fold OOF predictions before fitting CatBoost or LightGBM on the remaining residuals.

| Model family and contender | 5-fold CV RMSLE | OOF RMSE (USD) | SLSQP convex blend weight |
| :--- | :---: | :---: | :---: |
| Baseline LightGBM (raw target) | 0.12077 | $23,633 | 0.0% |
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

Running those 16 architectures on 2 CPU cores tripped two concrete bugs that I fixed in code and promoted into the reusable skill scripts.

### Bug 1: Uncentered targets breaking LightGBM DART (and XGBoost PseudoHuber)

My first LightGBM DART run returned 12.03 RMSLE, nearly equal to the mean of `log1p(SalePrice)`. Because DART drops trees stochastically at each boosting step, training directly on an uncentered target around 12.0 caused tree dropout shrinkage to decay predictions back toward zero faster than new trees rebuilt the intercept. Subtracting each fold's training mean and setting `xgboost_dart_mode=True` restored convergence:

```python
y_mu = float(y_log[tr_idx].mean())
model = lgb.LGBMRegressor(
    boosting_type="dart", xgboost_dart_mode=True, n_estimators=420, learning_rate=0.055, drop_rate=0.08
)
model.fit(X_tr, y_log[tr_idx] - y_mu)
oof_pred[va_idx] = model.predict(X_va) + y_mu
```

Later, during the Kaggle runs, the exact same uncentered-target mechanism blew up XGBoost with `objective="reg:pseudohubererror"` and `huber_slope=0.15` to 75,128 RMSLE because tiny initial Hessians far from the 12.0 intercept exploded Newton leaf steps; subtracting `y_mu` and setting `base_score=0.0` fixed it immediately.

### Bug 2: CatBoost choking on 43 raw string categoricals on 2 vCPUs

Passing all 43 string columns raw into CatBoost with default CPU settings forced online computation of high-order CTR hashes (`max_ctr_complexity=4`), burning nearly four minutes for a single 2-seed fit. Moving CatBoost onto the precomputed fold-safe Yeo-Johnson + OHE numeric matrix cut CPU wall time more than 10x and produced the top single model (0.1130). Later Kaggle experiments showed that capping `one_hot_max_size=12` and `max_ctr_complexity=2` also yields fast 72-second 10-fold fits when native string interactions are needed:

```python
CatBoostRegressor(
    iterations=900, learning_rate=0.03, depth=5, subsample=0.80,
    rsm=0.50, one_hot_max_size=12, max_ctr_complexity=2, cat_features=cat_cols
)
```

![OOF residual diversity heatmap and multi-family optimal convex blend weights](./assets/hill_climb_ensemble.png)

Panel A above explains why weak standalone models kept surviving convex optimization in [`ensemble_climb.py`](https://github.com/ArkAung/skills/blob/main/skills/hill-climb-ml-model/scripts/ensemble_climb.py). Tuned LightGBM and LightGBM ExtraTrees share `r = 0.952` residual correlation, whereas SVR (`r = 0.831` vs LightGBM) and PyTorch ResNet-PLR (`r = 0.850`) fail on different houses. Panel B shows the resulting non-negative convex mix pulling 26.3% from the Huber+CatBoost residual hybrid and 16.0% combined from SVR and ResNet-PLR, while switching the Level-2 meta-learner loss to Huber regression pushed 5-fold CV down to 0.1106.

## Breeding new combination rules inside nested CV

A static linear blend assumes one fixed recipe works best on both $39,300 Row 584 and $405,749 Row 1112, even when trees disagree wildly on an unusual sale. In [`genetic_breed.py`](https://github.com/ArkAung/skills/blob/main/skills/hill-climb-ml-model/scripts/genetic_breed.py), I evolved both the base weights and a discrete architecture gene choosing among six combination formulas: Arithmetic blend, Generalized Power-Mean, USD-Log Transform Hybrid, Trimmed Consensus, Uncertainty-Gated Disagreement Blend, and Regime-Gated Dual-Genome (which evolves two weight vectors separated by an evolvable price sigmoid gate).

```python
for f in np.unique(folds):
  tr, va = folds != f, folds == f
  best_genome, _, _ = evolve_combos(
      P_oof[tr], y_true[tr], allowed_modes=[4], use_huber_fitness=True, huber_delta=0.10, n_gen=35, pop_size=56
  )
  nested_oof[va] = eval_genome(best_genome, P_oof[va], disagree_idx, consensus[va])
```

Nesting the full 35-generation evolution inside each outer training fold prevented meta-overfitting, and changing the inner fitness function from L2 RMSLE to Huber loss stopped chromosomes from chasing two abnormal sales per fold. The Regime-Gated Dual species reached 0.1102 nested CV RMSLE, winning 4 of 5 folds over every standard blend and stacker.

![Animation of Genetic Algorithm population fitness and paradigm natural selection across 40 generations](./assets/anim_genetic_evolution.gif)

In Panel A of the evolution replay, the top genome breaks away from the population median within the first 15 generations while the top-10 elite band narrows sharply around generation 25. Panel B tracks paradigm share in the top-10 elites: Regime-Gated Dual and Trimmed Consensus squeeze out plain arithmetic and power-mean chromosomes once Huber fitness stabilizes tail penalties.

## Settling rankings with 130,500 Bradley-Terry duels

Aggregate RMSLE can reward a lucky prediction on two high-leverage outliers. To measure slice-by-slice reliability across all 30 clean models and meta-learners, I implemented an arena in [`elo_arena.py`](https://github.com/ArkAung/skills/blob/main/skills/hill-climb-ml-model/scripts/elo_arena.py) inspired by [LMSYS Chatbot Arena (Chiang et al., 2024)](https://arxiv.org/abs/2403.04132), pitting every pair across 300 random 50% subsamples of out-of-fold homes and fitting order-invariant Bradley-Terry maximum likelihood ratings with 80 bootstrap confidence intervals. Vectorizing the pairwise gradient inside `scipy.optimize` cut the 80-bootstrap runtime from over two minutes down to less than a second.

![Bar-chart race animation of models climbing and falling in the ELO Model Duel Arena](./assets/anim_elo_arena.gif)

Watching the bar-chart race settle over the 300 duel checkpoints makes the separation clear: the raw linear baseline drops to 969 ELO, CatBoost sits mid-pack at rank 13, and the genetically evolved Regime-Gated Dual pulls away to 2,375 ELO (95.7% win rate), beating the Huber stacker in 77% of head-to-head subsamples and [Caruana greedy](https://www.cs.cornell.edu/~caruana/ctp/ct.papers/caruana.icml04.icdm06long.pdf)/SLSQP ensembles in 97%.

| Arena rank | Contender | Family | ELO rating (95% CI) | Overall win rate | 5-fold CV RMSLE |
| :---: | :--- | :--- | :---: | :---: | :---: |
| 1 | GA-Evolved: Regime-Gated Dual | Genetic Evolved | 2,375 [2324, 2440] | 95.7% | 0.11023 |
| 2 | Apex Genetic Super-Ensemble | Super-Ensemble | 2,230 [2190, 2289] | 91.4% | 0.11061 |
| 3 | Stacker: Huber Robust | Stacker | 2,190 [2154, 2240] | 89.9% | 0.11062 |
| 7 | Ensemble: SLSQP Convex | Ensemble | 1,846 [1819, 1879] | 73.5% | 0.11183 |
| 13 | CatBoost (Oblivious 2-seed) | GBDT | 1,617 [1590, 1643] | 59.1% | 0.11297 |
| 27 | PyTorch ResNet-PLR | Deep Learning | 1,013 [980, 1054] | 17.5% | 0.11994 |
| 28 | Baseline LightGBM (raw) | Baseline | 969 [920, 1009] | 15.1% | 0.12077 |

![Head-to-head pairwise model duel win matrix and price-regime mastery chart](./assets/elo_arena_duels.png)

Panel A plots the pairwise win matrix where Row 1 (`GA: Regime-Gated Dual`) stays deep blue across every column (86% over rank 2 through 100% over raw baseline), while Panel B splits the homes into economy, mid-market, and luxury thirds to show that the gain holds across cheap and expensive houses alike.

## Opening the 586-home vault once

When I unlocked the untouched 586-home holdout split, every model shifted higher by roughly 0.018 RMSLE compared with cross-validation because the random 20% split trapped Ames Housing's two worst non-market sales inside the vault: a $12,789 distress sale and a 5,642-square-foot partial sale at $160,000. Across all 586 homes, the champion cut MAE from $13,677 down to $12,352 ($7,445 median dollar error, R^2 = 0.9060), and across the 584 normal market homes, untouched RMSLE dropped to 0.1033.

| Untouched holdout slice | Baseline LightGBM | CatBoost (single) | GA Regime-Gated Dual |
| :--- | :---: | :---: | :---: |
| All 586 holdout homes (RMSLE) | 0.13621 | 0.12912 | 0.12819 |
| All 586 holdout homes (RMSE USD) | $24,479 | $22,937 | $23,700 |
| 584 normal sales (excluding 2 extreme sales) | 0.11303 | 0.10457 | 0.10333 |

![Untouched test fit, error compression across every price decile D1 to D10, and dollar error distribution](./assets/hill_climb_diagnostics.png)

In the three panels above, scatter points hug the diagonal cleanly up to $500k, the blue GA bars squeeze down the extreme error spikes at decile D1 (distress and low-end homes) and D10 (luxury homes) compared with gray baseline bars, and the absolute error histogram pulls mass leftward toward the $7,445 median.

## Taking the loop live on Kaggle: from 0.1244 to a self-evolving scientist

Lab validation on 2,344 rows from the public Ames dump is forgiving because you share the distribution with the whole 2,930-row file. Kaggle's live competition (`house-prices-advanced-regression-techniques`) restricts training to the official 1,460 rows in `train.csv` and scores 1,459 hidden `test.csv` rows. Roughly 88 entries on the live leaderboard sit below 0.105 down to 0.0000 by looking up the public file; among the 4,500+ legitimate models above 0.105, Top 10% sits near 0.1195 and Top 5% near 0.1165.

My first Kaggle submission (`v1`, BayesianRidge stacking 16 base models) looked strong locally at 0.1048 10-fold CV, then landed at 0.1244 on the live leaderboard (Rank #1,590). Inspecting `test.csv` without ever touching test labels exposed four bugs inside 90 seconds, which I codified into [`oof_diagnostics.py`](https://github.com/ArkAung/skills/blob/main/skills/hill-climb-ml-model/scripts/oof_diagnostics.py):

1. Missing `GarageYrBlt` values filled with `0.0` plus an actual `GarageYrBlt = 2207` typo in `test.csv` clipped 78 test rows onto the ±8.0 Yeo-Johnson bound.
2. `OneHotEncoder(min_frequency=3)` dropped rare commercial-zone levels (`MSZoning = C (all)`, 15 test rows), while global mode fills broke `MSSubClass` zoning and `"Typ"` `Functional` defaults.
3. Passing outer validation folds `(X_va, y_va)` into early stopping made OOF inputs mildly optimistic across 146-row folds.
4. BayesianRidge assigned negative and amplified weights across those collinear early-stopped columns, inflating `pred_log_std` past the true target spread.

Fixing those four leaks in `v2` (domain NA rules, `boxcox1p(0.15)`, zero outer-val early stopping, non-negative convex GA) dropped public LB error to 0.1212 (+695 ranks). Inspecting `test.csv` extremes caught one more failure on `Id = 2550` (a 5,095-square-foot Edwards partial sale): clean-1,458 linear and kernel models extrapolated up to $953k while trees stayed bounded near $575k. Keeping all 1,460 official training rows and bridging the all-rows SLSQP champion with `v2` dropped Kaggle error again to 0.1190 (Rank #494, Top 8.9% legitimate).

Instead of stopping at manual patches, I formalized the error-driven upgrade cycle into [`self-evolving-ml-scientist`](https://github.com/ArkAung/skills/tree/main/skills/self-evolving-ml-scientist). First, [`residual_archaeology.py`](https://github.com/ArkAung/skills/blob/main/skills/self-evolving-ml-scientist/scripts/residual_archaeology.py) scanned all 1,460 official rows alongside adversarial train-vs-test validation (ROC-AUC 0.5116) and exposed where residual error concentrated: the worst 1% of houses generated 30.1% of total MSE, `CentralAir = N` carried 1.75x average RMSE, `SaleCondition = Abnorml` carried a -0.0529 bias, and extreme price deciles suffered classic shrinkage (D1 bias -0.0870, D10 bias +0.0533).

Cycle 1 (`v4`) attacked those exact pockets across four orthogonal axes inside [`paradigm_spawner.py`](https://github.com/ArkAung/skills/blob/main/skills/self-evolving-ml-scientist/scripts/paradigm_spawner.py): multiplicative `log(SalePrice / EffectiveSF)` target decomposition (`TargetRatioDecomposer`), soft Cauchy-IRLS leverage downweighting (`compute_cauchy_irls_weights`), archaeology regime interactions paired with ordered native-CTR CatBoost, and bidirectional forward/reverse residual hybrids plus Tukey Trimean Quantile LightGBM (`0.25*Q25 + 0.50*Q50 + 0.25*Q75`). Co-evolution in [`meta_coevolution.py`](https://github.com/ArkAung/skills/blob/main/skills/self-evolving-ml-scientist/scripts/meta_coevolution.py) crowned Uncertainty-Gated GA at 0.1120 honest All-1,460 10-fold CV (down from 0.1167 in `v3`) and beat `v3`'s standalone All-1,460 live score.

Cycle 2 (`v5`) targeted the single calibration warning left in Cycle 1: anomaly-cleaned linear splines extrapolated past $1,033,943 on out-of-range test rows. Wrapping unbounded linear and PyTorch ResNet-PLR predictions in a smooth `tanh` anchor around the All-1,460 oblivious tree median cured the tail explosion while preserving interior slope accuracy:

```python
def soft_tail_guard(pred_unbounded: np.ndarray, pred_anchor: np.ndarray, max_dev: float = 0.25) -> np.ndarray:
  diff = np.asarray(pred_unbounded, dtype=float) - np.asarray(pred_anchor, dtype=float)
  scale = max(float(max_dev), 1e-6)
  return np.asarray(pred_anchor, dtype=float) + scale * np.tanh(diff / scale)
```

With `max_dev` selected strictly inside each outer training fold (0.16), tail-guarding cut the clean-slope spline model's honest All-1,460 10-fold error from 0.1276 down to 0.1116 in zero seconds of extra training time. After adding tail-guarded PyTorch ResNet-PLR, a fold-wise MLE Box-Cox transform paradigm, and seed-bagged CatBoost elites while pruning high-variance hybrids, Cycle 2 (`v5`) reached 0.1109 honest All-1,460 CV and broke past the 0.1190 barrier on live Kaggle at 0.11895 (Rank #483, Top 8.69% legitimate) without touching the v2 clean-1458 files manually.

| Kaggle submission | Pipeline and change | Honest All-1460 CV | Public LB RMSLE | Rank (of 4,636+) |
| :--- | :--- | :---: | :---: | :---: |
| Sub 1 (`v1`) | 1,458 rows, BayesianRidge stacker, early-stop + `GarageYrBlt` clip bug | `0.10478` (leaky) | `0.12439` | `#1,590` (Top 33.0% legit) |
| Sub 2 (`v2`) | 1,458 rows, domain cleaning, `boxcox1p`, zero ES leak, GA Regime-Gated | `0.10699` (clean) | `0.12121` | `#895` (Top 17.7% legit) |
| Sub 3 (`v3 All-1460`) | All 1,460 rows, centered PseudoHuber, SLSQP Convex ELO #1 | `0.11669` | `0.11959` | `#556` (Top 10.3% legit) |
| Sub 4 (`v3 Portfolio`) | 55% All-1,460 ELO #1 + 30% v2 GA Regime-Gated + GBDT/ResNet-PLR | `0.11669` | `0.11904` | `#494` (Top 8.9% legit) |
| Sub 5 (`v4 Cycle 1`) | Standalone 4-axis paradigms (`Price/EffSF`, NativeCTR, Cauchy-IRLS, GA) | `0.11198` | `0.11923` | `#516` (Top 9.4% legit) |
| Sub 6 (`v5 Cycle 2`) | Tail-guarded clean-slope (`0.11155`) + ResNet-PLR + Box-Cox + SLSQP ELO #1 | `0.11086` | **`0.11895`** | **`#483` (Top 8.7% legit)** |

![Live Kaggle House Prices public leaderboard progression across submissions](./assets/kaggle_live_climb.png)

Panel A above plots the drop in public leaderboard error against real December 2026 percentile cutoffs, crossing inside the legitimate Top 10% (`0.11947`) by Submission 3 and pushing to a new personal best (`0.11895`) in Cycle 2. Panel B charts the corresponding leaderboard jump of 1,107 places from `#1,590` to `#483` once domain cleaning, zero-leakage folds, and tail-guarded all-rows co-evolution replaced naive validation scores.

## What survives contact with an unseen leaderboard

Running the full loop on both the 2,930-row Ames split and Kaggle's blind 1,460-row leaderboard established one practical boundary: nearly two thirds of local CV improvements evaporate if uncleaned year typos hit scaler bounds, early stopping peeks at outer validation folds, or linear meta-weights extrapolate past the tree hull.

All scripts from both skills, including [`cv_and_ledger.py`](https://github.com/ArkAung/skills/blob/main/skills/hill-climb-ml-model/scripts/cv_and_ledger.py), [`elo_arena.py`](https://github.com/ArkAung/skills/blob/main/skills/hill-climb-ml-model/scripts/elo_arena.py), [`oof_diagnostics.py`](https://github.com/ArkAung/skills/blob/main/skills/hill-climb-ml-model/scripts/oof_diagnostics.py), [`residual_archaeology.py`](https://github.com/ArkAung/skills/blob/main/skills/self-evolving-ml-scientist/scripts/residual_archaeology.py), [`paradigm_spawner.py`](https://github.com/ArkAung/skills/blob/main/skills/self-evolving-ml-scientist/scripts/paradigm_spawner.py), [`meta_coevolution.py`](https://github.com/ArkAung/skills/blob/main/skills/self-evolving-ml-scientist/scripts/meta_coevolution.py), and [`meta_memory.py`](https://github.com/ArkAung/skills/blob/main/skills/self-evolving-ml-scientist/scripts/meta_memory.py), are packaged at [`github.com/ArkAung/skills`](https://github.com/ArkAung/skills) (`agy plugin install https://github.com/ArkAung/skills.git`). Even with six combination paradigms and 130,500 Bradley-Terry duels in the loop, catching the `GarageYrBlt = 2207` clip bug and bounding test prediction variance against `train.csv` accounted for more real Kaggle leaderboard gain (`0.12439` to `0.11895`, `+1,107` places) than any single neural or GBDT tweak.
