# Breeding ensembles and staging 130,500 ELO duels to price 2,344 houses

Building a six-paradigm genetic algorithm, training a Fourier-embedded neural network, and staging 130,500 Bradley-Terry duels just to predict house prices in Ames, Iowa is absurd overkill. On a 2,344-row dataset, a default CatBoost script finishes in ten seconds and gets you most of the way there.

I built the heavy machinery anyway because small, noisy tabular datasets expose every mistake a model-selection loop can make. A 15-minute run on a 2-vCPU Colab machine lets you watch folds overfit in real time, inspect individual $80,000 misses by hand, and verify whether a new meta-learner survives both a locked holdout vault and live submissions on the [Kaggle House Prices competition](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques).

Along the way, my loop hit four subtle failures that aggregate cross-validation hides: an uncentered tree dropout collapse to 12.03 RMSLE, a 4-minute categorical hashing stall on CPU, early-stopped base models leaking into a BayesianRidge stacker that scored 0.1048 on local folds before sinking to 0.1244 on Kaggle, and unconstrained linear splines extrapolating past $1M on a 5,095-square-foot partial sale. Tracking down each failure turned a one-off tuning script into the automated validation and model-generation pipeline packaged in [`ArkAung/skills`](https://github.com/ArkAung/skills).

## Locking the holdout vault and automating reversals

On 2,344 training homes, re-splitting folds between runs buys you 0.0005 RMSLE out of thin air. So before fitting Iteration 0 on the 2,930-home Ames Housing dataset ([De Cock, 2011](https://doi.org/10.1080/10691898.2011.11889627)), I carved off a stratified 20% vault (586 homes) and blocked every feature check, scaling transform, ensemble search, and ELO duel from reading it until the end.

The remaining 2,344 homes went into one locked 5-fold stratified split persisted at `cv_folds.npy` using [`cv_and_ledger.py`](https://github.com/ArkAung/skills/blob/main/skills/hill-climb-ml-model/scripts/cv_and_ledger.py). Every hypothesis had to clear a two-condition `KEEP` gate in code (`min_delta = 1e-5`, `strong_delta = 4e-4` in the arena runner; `5e-4` default in the library) before modifying the active state:

```python
min_delta, strong_delta = 1e-5, 4e-4
consistent = is_better(overall, self.best_score, min_delta) and folds_won >= 3
strong_low_var = is_better(overall, self.best_score, strong_delta) and (cv_std <= self.best_std + 5e-4)
decision = "KEEP" if (is_first or consistent or strong_low_var) else "REVERT"
```

When PCA plus Isolation Forest lowered mean 5-fold RMSLE while only winning 2 of 5 folds and pushing fold standard deviation up by +0.0020, the gate logged `REVERT` automatically and deleted those features from the pipeline.

## Twenty-seven iterations and three houses that kept breaking

Across 27 logged hypotheses in `hill_climb_log.csv`, 19 failed the gate.

![Animation of 27 hill-climbing iterations showing KEEP breakthroughs vs REVERT dead-ends](./assets/anim_hill_climb.gif)

Long runs of gray X markers sit flat whenever a feature batch improved mean CV slightly at the cost of fold-to-fold instability. The step-function floor only drops when log-target alignment, five core appraisal totals, CatBoost, and Huber stacking clear the 3-of-5 fold bar.

Iteration 0 fit default LightGBM directly on raw dollar `SalePrice` and logged 0.1208 CV RMSLE. Pulling the worst 5% of out-of-fold misses revealed skewed failure modes across cheap, antique, and luxury homes, visible in three real houses I tracked from start to finish:

| Ames house | Physical specs and actual `SalePrice` | Iter 0 raw LightGBM | CatBoost (single) | Huber stacker | GA Regime-Gated Dual |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Row 584 (`BrkSide`) | 334 sq ft, zero basement, `OverallQual=1`, built 1946, no AC: $39,300 | $56,546 (+$17,246) | $44,644 | $47,399 | $40,345 (+$1,045) |
| Row 1413 (`OldTown`) | 2,358 sq ft, `OverallQual=8`, built 1872, no AC, no garage: $122,000 | $204,726 (+$82,726) | $148,597 | $140,076 | $140,491 |
| Row 1112 (`Somerst`) | 2,640 sq ft + 2,036 sq ft basement, `OverallQual=9`, 2006 `Partial`: $405,749 | $478,160 (+$72,411) | $446,277 | $431,874 | $429,759 (+$24,010) |

On Row 584, squared dollar loss barely reacted to a $17,246 overshoot on a 334-square-foot cottage, even though that miss equals +0.364 log error. Switching the training target to `log1p(SalePrice)` in Iteration 1 cut fold-to-fold standard deviation nearly in half across 4 of 5 folds, and stripping 25 noisy property ratios back to five appraisal totals (`TotalSF`, `TotalBath`, `HouseAge`, `RemodAge`, and `TotalPorchSF`) won 4 of 5 folds again.

Row 1112 showed the luxury-tail problem: raw LightGBM overshot the 2006 Somerst build by $72,411 before tree-plus-linear blending pulled the error down to $24,010. Row 1413, by contrast, resisted every model in the study: 2,358 square feet and `OverallQual = 8` in `OldTown` kept every prediction above $140,000 (with the GA landing at $140,491, $415 behind the Huber stacker), because standard tabular columns could not price the compound discount of an 1872 structure with zero central air, zero garage, and 205 square feet of low-quality finish selling for $122,000.

## Adding linear, kernel, and Fourier networks to fix tree staircases

Once feature iterations stalled on LightGBM, I trained 17 engineered-feature models across five architecture families (tree and bagging ensembles, regularized linear models, kernel machines, Fourier tabular networks, and two-stage residual hybrids) on the same locked 5-fold split.

Symmetric oblivious-tree boosting via CatBoost ([Prokhorenkova et al., 2018](https://arxiv.org/abs/1706.09516)) emerged as the strongest single model at 0.1130 CV RMSLE. Regularized Huber regression landed at 0.1165 using pure hyperplanes on fold-safe Yeo-Johnson and `RobustScaler` features, while a 2-block PyTorch Tabular ResNet using Periodic/Fourier numerical embeddings from [Gorishniy et al. (2022)](https://arxiv.org/abs/2203.05556) ([`tabular_resnet_plr.py`](https://github.com/ArkAung/skills/blob/main/skills/hill-climb-ml-model/scripts/tabular_resnet_plr.py)) learned smooth continuous thresholds without tree staircases. I also trained two two-stage residual hybrids that fit a Huber or ElasticNet baseline on inner 4-fold OOF predictions before fitting CatBoost or LightGBM on the remaining residuals. The table below shows 10 engineered contenders alongside the raw-target baseline (omitting seven zero-weight variants: Ridge, Lasso, ElasticNet, polynomial KernelRidge, HistGBDT, lossguide XGBoost, and ExtraTrees bagging):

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

Running those 17 models on 2 CPU cores tripped two concrete bugs that I fixed in code and promoted into the reusable skill scripts.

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

Later, during the Kaggle runs, the exact same uncentered-target mechanism blew up XGBoost with `objective="reg:pseudohubererror"` and `huber_slope=0.15` to 75,128 RMSLE (raw log-space predictions diverged past 75,000) because tiny initial Hessians far from the 12.0 intercept exploded Newton leaf steps; subtracting `y_mu` and setting `base_score=0.0` fixed it immediately.

### Bug 2: CatBoost choking on 43 raw string categoricals on 2 vCPUs

Passing all 43 string columns raw into CatBoost with default CPU settings forced online computation of high-order CTR hashes (`max_ctr_complexity=4`), burning nearly four minutes for a single 2-seed fit. Moving CatBoost onto the precomputed fold-safe Yeo-Johnson + OHE numeric matrix cut CPU wall time more than 10x and produced the top single model (0.1130). Later Kaggle experiments showed that capping `one_hot_max_size=12` and `max_ctr_complexity=2` also yields fast 72-second 10-fold fits when native string interactions are needed:

```python
CatBoostRegressor(
    iterations=900, learning_rate=0.03, depth=5, subsample=0.80,
    rsm=0.50, one_hot_max_size=12, max_ctr_complexity=2, cat_features=cat_cols
)
```

![OOF residual diversity heatmap and multi-family optimal convex blend weights](./assets/hill_climb_ensemble.png)

Panel A above explains why weaker standalone models survived convex optimization in [`ensemble_climb.py`](https://github.com/ArkAung/skills/blob/main/skills/hill-climb-ml-model/scripts/ensemble_climb.py): tuned LightGBM and LightGBM ExtraTrees share `r = 0.952` residual correlation, whereas SVR (`r = 0.831` vs LightGBM) and PyTorch ResNet-PLR (`r = 0.850`) err on different houses. Panel B also surfaces the largest surprise in the table: SLSQP gave its top 26.3% weight to the Huber+CatBoost residual hybrid (0.1165 standalone) while zeroing standalone Huber linear, because that hybrid correlated at `r = 0.9999` with Huber linear's global hyperplane while sitting at `r = 0.83` to `0.88` against the pure GBDTs. Replacing L2 meta-optimization with a Huber stacker pushed 5-fold CV down further to 0.1106.

## Breeding new combination rules inside nested CV

A static linear blend assumes one fixed recipe works on both $39,300 Row 584 and $405,749 Row 1112. In [`genetic_breed.py`](https://github.com/ArkAung/skills/blob/main/skills/hill-climb-ml-model/scripts/genetic_breed.py), I implemented six combination formulas: Arithmetic blend, Generalized Power-Mean, USD-Log Transform Hybrid, Trimmed Consensus, Regime-Gated Dual-Genome (two weight vectors separated by an evolvable price sigmoid gate), and Uncertainty-Gated Disagreement Blend.

I ran the evolutionary search in two stages. First, an unconstrained 40-generation run across all six formulas (`allowed_modes=[0, 1, 2, 3, 4, 5]`, Huber loss `delta = 0.12`) explored which paradigms survived on the full OOF matrix; `Uncertainty-Gated` led early rounds before `Trimmed Consensus` swept the top-10 elites. Second, to prevent meta-overfitting on all 2,344 rows at once, I evaluated both the unconstrained multi-paradigm breeder and isolated single-paradigm species (`allowed_modes=[4]`, `[5]`, and `[2]`) strictly inside nested 5-fold CV (`32` generations, `pop_size = 50` per outer training fold). Locking inner evolution to `allowed_modes=[4]` (`Regime-Gated Dual`) generalized best out-of-fold at 0.1102 RMSLE (beating unconstrained multi-paradigm at 0.1110) and won 4 of 5 folds over every standard blend and stacker:

```python
for f in range(5):
  tr, va = folds != f, folds == f
  best_genome, _, _ = evolve_population(
      P_oof[tr], y_log[tr], tree_idx, lin_idx,
      allowed_modes=[4], use_huber_fitness=True, n_gen=32, pop_size=50, seed=42 + f
  )
  nested_oof[va] = eval_genome(best_genome, P_oof[va], tree_idx, lin_idx, cons_oof[va])
```

Inspecting the five evolved fold genomes showed what that dual gate learned. Across folds, the sigmoid price threshold converged between `log1p = 11.53` and `11.63` (a mean cutoff near $105,200): below $105k, the economy sub-genome put roughly 63% of its weight on linear and residual-hybrid models (19.0% ElasticNet+LightGBM hybrid, 18.9% Huber+CatBoost hybrid, 9.9% ElasticNet, 9.1% Lasso, 6.1% Huber linear, plus 11.6% LightGBM ExtraTrees) to curb leaf overshoots on small cottages like Row 584; above $105k, the upper-tier sub-genome shifted toward nonlinear trees, Fourier networks, and kernels (21.8% CatBoost, 21.7% Huber+CatBoost hybrid, 11.2% PyTorch ResNet-PLR, 9.4% tuned LightGBM, 7.9% LightGBM ExtraTrees, and 7.6% SVR).

![Animation of Genetic Algorithm population fitness and paradigm natural selection across 40 generations](./assets/anim_genetic_evolution.gif)

In the unconstrained 40-generation replay above, the top chromosome breaks away from the population median within 15 generations while `Uncertainty-Gated` gives way to `Trimmed Consensus` across all ten elite slots on full OOF, illustrating why nested fold isolation was necessary to catch Regime-Gated Dual's stronger out-of-fold transfer.

## Settling rankings with 130,500 Bradley-Terry duels

Aggregate RMSLE can reward a lucky prediction on two high-leverage outliers. To check slice-by-slice consistency across all 30 clean models and meta-learners, I built an arena in [`elo_arena.py`](https://github.com/ArkAung/skills/blob/main/skills/hill-climb-ml-model/scripts/elo_arena.py) inspired by [LMSYS Chatbot Arena (Chiang et al., 2024)](https://arxiv.org/abs/2403.04132), pitting every pair across 300 random 50% subsamples of out-of-fold homes and fitting order-invariant Bradley-Terry maximum likelihood ratings (vectorizing the pairwise gradient inside `scipy.optimize` cut 80-bootstrap runtime from two minutes to under a second). Because 300 random 50% draws from the same 2,344 OOF rows overlap heavily, paired subsampling measures dominance consistency across dataset slices instead of independent-sample statistical significance, which stretches the ELO gap (2,375 vs 2,190 for a 0.0004 RMSLE edge) and produces tighter 95% intervals than fresh holdout draws would.

![Bar-chart race animation of models climbing and falling in the ELO Model Duel Arena](./assets/anim_elo_arena.gif)

Watching the bar-chart race settle over the 300 duel checkpoints shows the ordering stabilize: the raw LightGBM baseline sinks to 969 ELO, standalone CatBoost lands mid-pack at rank 13, and Regime-Gated Dual pulls away to 2,375 ELO (95.7% win rate), outscoring the Huber stacker on 77% of subsamples and [Caruana greedy](https://www.cs.cornell.edu/~caruana/ctp/ct.papers/caruana.icml04.icdm06long.pdf)/SLSQP blends on 97%.

| Arena rank | Contender | Family | ELO rating (95% CI) | Overall win rate | 5-fold CV RMSLE |
| :---: | :--- | :--- | :---: | :---: | :---: |
| 1 | GA-Evolved: Regime-Gated Dual | Genetic Evolved | 2,375 [2329, 2445] | 95.7% | 0.11023 |
| 2 | Apex Genetic Super-Ensemble | Super-Ensemble | 2,230 [2190, 2289] | 91.4% | 0.11061 |
| 3 | Stacker: Huber Robust | Stacker | 2,190 [2154, 2240] | 89.9% | 0.11062 |
| 7 | Ensemble: SLSQP Convex | Ensemble | 1,846 [1819, 1879] | 73.5% | 0.11183 |
| 13 | CatBoost (Oblivious 2-seed) | GBDT | 1,617 [1590, 1643] | 59.1% | 0.11297 |
| 27 | PyTorch ResNet-PLR | Deep Learning | 1,013 [978, 1044] | 17.5% | 0.11994 |
| 28 | Baseline LightGBM (raw) | Baseline | 969 [915, 1011] | 15.1% | 0.12077 |

![Head-to-head pairwise model duel win matrix and price-regime mastery chart](./assets/elo_arena_duels.png)

Across the head-to-head win matrix and price-tier breakdown above, `GA: Regime-Gated Dual` beats rank 2 in 86% of subsamples and holds its lead across economy, mid-market, and luxury thirds alike.

## Opening the 586-home vault once

When I unlocked the untouched 586-home holdout split, every model shifted higher by roughly 0.018 RMSLE compared with cross-validation because the random 20% split trapped Ames Housing's two worst non-market sales inside the vault: a $12,789 distress sale and a 5,642-square-foot partial sale at $160,000. Across all 586 homes, the GA ensemble cut MAE from $13,677 down to $12,352 ($7,445 median dollar error, R² = 0.9060), and across the 584 normal market homes, untouched RMSLE dropped to 0.1033.

| Untouched holdout slice | Baseline LightGBM | CatBoost (single) | GA Regime-Gated Dual |
| :--- | :---: | :---: | :---: |
| All 586 holdout homes (RMSLE) | 0.13621 | 0.12912 | 0.12819 |
| All 586 holdout homes (RMSE USD) | $24,479 | $22,937 | $23,700 |
| 584 normal sales (excluding 2 extreme sales) | 0.11303 | 0.10457 | 0.10333 |

Notice in Row 2 that standalone CatBoost beat the GA ensemble on raw dollar RMSE ($22,937 vs $23,700) even while losing on RMSLE: optimizing log-space error weights a 10% miss on a $40,000 cottage equally with a 10% miss on a $500,000 home, trading slightly larger dollar residuals on luxury outliers for tighter percentage accuracy across lower-priced properties.

![Untouched test fit, error compression across every price decile D1 to D10, and dollar error distribution](./assets/hill_climb_diagnostics.png)

On the holdout diagnostic plots above, predictions hug the diagonal up to $500k while compressing baseline error spikes at both the distress tail (D1) and luxury tail (D10), pulling the absolute dollar error distribution down to its $7,445 median.

## Taking the loop live on Kaggle: from 0.1244 to 0.1182

Lab validation on 2,344 rows from the public Ames file is forgiving because train and holdout splits come from the same clean table. Kaggle's live competition (`house-prices-advanced-regression-techniques`) restricts training to 1,460 official rows in `train.csv` and scores 1,459 hidden `test.csv` rows. Roughly 88 entries on the live leaderboard sit below 0.105 down to 0.0000 by looking up the public dataset; among the 4,500+ legitimate entries above 0.105, Top 10% sits near 0.1195 and Top 5% near 0.1165.

My first two submissions followed standard Ames practice by dropping the two well-known partial-sale outliers above 4,000 square feet of living area (`GrLivArea > 4000`) from `train.csv`, leaving 1,458 training rows. Submission 1 (`v1`, BayesianRidge stacking 16 base models) scored 0.1048 on 10-fold CV, then sank to 0.1244 on the live leaderboard (Rank #1,590). Auditing `test.csv` feature distributions without ever touching test labels exposed four bugs inside 90 seconds, which I automated in [`oof_diagnostics.py`](https://github.com/ArkAung/skills/blob/main/skills/hill-climb-ml-model/scripts/oof_diagnostics.py):

1. Missing `GarageYrBlt` values filled with `0.0` plus an actual `GarageYrBlt = 2207` typo in `test.csv` clipped 78 test rows onto the ±8.0 Yeo-Johnson bound.
2. `OneHotEncoder(min_frequency=3)` dropped rare commercial-zone levels (`MSZoning = C (all)`, 15 test rows), while global mode fills broke `MSSubClass` zoning and `"Typ"` `Functional` defaults.
3. Passing outer validation folds `(X_va, y_va)` into base-model early stopping made Level-1 OOF inputs mildly optimistic across 146-row folds.
4. BayesianRidge assigned negative and amplified weights across those collinear early-stopped columns, inflating `pred_log_std` past the true target spread.

Fixing those four leaks on the 1,458-row split in `v2` (domain NA rules, `boxcox1p(0.15)`, zero outer-val early stopping, non-negative convex GA) cut public LB error to 0.1212 (+695 ranks). Checking `test.csv` extremes then caught a fifth failure on `Id = 2550` (a 5,095-square-foot Edwards partial sale): linear and kernel models fit on the 1,458-row split extrapolated up to $953k because they had never seen a 4,000+ square-foot partial sale, while trees stayed bounded near $575k. Restoring all 1,460 official training rows in `v3` and blending that all-rows SLSQP model with `v2` (`v3 Portfolio`) dropped Kaggle error to 0.1190 (Rank #494, Top 8.9% legitimate).

To push further without manual guesswork, I built an automated error-slicing and model-generation workflow in [`self-evolving-ml-scientist`](https://github.com/ArkAung/skills/tree/main/skills/self-evolving-ml-scientist). Running [`residual_archaeology.py`](https://github.com/ArkAung/skills/blob/main/skills/self-evolving-ml-scientist/scripts/residual_archaeology.py) across all 1,460 official rows alongside adversarial train-vs-test validation (ROC-AUC 0.5116) pinpointed where baseline error concentrated: the worst 1% of houses generated 30.1% of total MSE, `CentralAir = N` carried 1.75x average RMSE, `SaleCondition = Abnorml` carried a -0.0529 bias, and extreme price deciles showed classic shrinkage (D1 bias -0.0870, D10 bias +0.0533).

Cycle 1 (`v4`) targeted those four error pockets through [`paradigm_spawner.py`](https://github.com/ArkAung/skills/blob/main/skills/self-evolving-ml-scientist/scripts/paradigm_spawner.py) with four distinct model designs:

- Predicting `log(SalePrice / EffectiveSF)` before multiplying footprint back out, cutting target standard deviation by 42% and removing tree ceiling bias on large floorplans.
- Fitting B-splines with smooth Cauchy-IRLS sample weights that downweight extreme training-fold residuals without deleting rows.
- Feeding targeted quality, age, and air-conditioning interactions into ordered CatBoost with capped categorical combinations.
- Adding two-way linear-tree residual hybrids alongside a Tukey trimean quantile LightGBM (`0.25 * Q25 + 0.50 * Q50 + 0.25 * Q75`) to reduce skew sensitivity.

Combining those candidates in [`meta_coevolution.py`](https://github.com/ArkAung/skills/blob/main/skills/self-evolving-ml-scientist/scripts/meta_coevolution.py) cut honest All-1,460 10-fold CV from 0.1167 down to 0.1120, yet live Kaggle error landed at 0.1192 (Rank #516), slipping 22 spots behind `v3 Portfolio` (#494). Pre-submission calibration logs persisted by [`meta_memory.py`](https://github.com/ArkAung/skills/blob/main/skills/self-evolving-ml-scientist/scripts/meta_memory.py) showed why: fold-cleaned linear splines inside the pool were still blowing up past $1,033,943 on out-of-range test rows.

Cycle 2 (`v5`) fixed that tail explosion directly. Wrapping unbounded linear and PyTorch ResNet-PLR predictions in a smooth `tanh` guardrail around the All-1,460 oblivious-tree median bounded extreme test rows while keeping interior linear slopes intact:

```python
def soft_tail_guard(pred_unbounded: np.ndarray, pred_anchor: np.ndarray, max_dev: float = 0.25) -> np.ndarray:
  diff = np.asarray(pred_unbounded, dtype=float) - np.asarray(pred_anchor, dtype=float)
  scale = max(float(max_dev), 1e-6)
  return np.asarray(pred_anchor, dtype=float) + scale * np.tanh(diff / scale)
```

With `max_dev` tuned strictly inside each outer training fold (0.16), tail-guarding cut the fold-cleaned spline model's honest All-1,460 10-fold error from 0.1276 down to 0.1116 in zero extra training time. Adding tail-guarded PyTorch ResNet-PLR, a fold-wise MLE Box-Cox model, and seed-bagged CatBoost models while pruning high-variance hybrids took Cycle 2 (`v5`) to 0.1109 honest All-1,460 CV and broke below 0.1190 on live Kaggle (Rank #483, Top 8.7% legitimate).

Cycle 3 (`v6`) split the clean-slope linear family into separate tail-guarded Lasso, ElasticNet, RBF SVR, and KernelRidge models so meta-learners could weight each penalty geometry independently, and paired `Price / EffectiveSF` ratio targets with tail-guarded splines (`PPSF_FoldClean_Guard_SplineLassoSVR`) to reach 0.1106 honest All-1,460 CV from a single model. Caruana greedy selection and regularized SLSQP reached 0.1098 honest All-1,460 CV with zero `oof_diagnostics.py` warnings (automatically rejecting piecewise tail stretching when it improved only 7 of 10 folds) and lowered standalone All-1,460 Kaggle error again to 0.1188 (Rank #471).

Cycle 4 (`v8a`, run after Subscription 8) dug deeper into what `v6` still missed across all 1,460 rows. Residual scanning exposed negative bias on rare commercial zoning (`MSZoning = C (all)`, -0.1206 mean log error across 10 training rows and 15 test rows), defective `Functional` grades (-0.0960 on `Maj2`), low condition (`OverallCond = 3`, -0.0586), and railway/arterial proximity (`Condition1 = RRAe`, -0.0613). Regression checks also showed why naive `Price / EffectiveSF` ratio targets carried omitted-variable distortion: once quality, condition, and age are controlled for, partial living-area elasticity in `train.csv` is 0.5819, not 1.0. To address both gaps, Cycle 4 tested three new model primitives inside [`paradigm_spawner.py`](https://github.com/ArkAung/skills/blob/main/skills/self-evolving-ml-scientist/scripts/paradigm_spawner.py) using an updated feature view with low-smoothing (`smoothing = 2.5`) target encoding on rare regimes:

- A structural Huber hedonic index (`HedonicIndexDecomposer`, clipped strictly to training-fold quantile ranges) compressing target residual standard deviation from 0.3993 down to 0.1372 while capturing the -0.2494 log discount on `C (all)` parcels directly.
- Exact Cholesky Gaussian Process regression (`fit_predict_gpr_oof` with a Matern 3/2 plus dot-product kernel) returning per-house epistemic uncertainty alongside smooth manifold predictions.
- A shrinkage-regularized Nadaraya-Watson comparable-sales adjuster (`LocalCompAppraiser`) smoothing inner-OOF hedonic residuals across the 18 nearest physical neighbor sales.

Throwing every Cycle 4 experiment unpruned into a 24-model arena degraded ensemble CV from 0.1098 to 0.1102 because axis-aligned gradient boosted trees lost accuracy on dense hedonic residuals (0.1158 vs 0.1129 for direct CatBoost). Running marginal nested-CV checks sorted signal from noise: adding Cholesky GPR (0.1151 solo, earning 11.3% SLSQP weight) and the v2-feature ratio spline (0.1114 solo, 14.8% SLSQP weight) on top of pruned Cycle 3 elites pushed honest All-1,460 10-fold CV down to a new low of 0.1097 while cutting the comparable-sales adjuster and hedonic trees before meta-blending.

![Residual archaeology diagnostic pockets and 4-axis paradigm CV progression across cycles](./assets/residual_archaeology_and_paradigms.png)

Panel A above ranks the error slices uncovered on all 1,460 official rows, led by the worst 1% outlier slice at 0.656 RMSLE and older homes lacking central air (`CentralAir = N`, 0.212 RMSLE). Panel B traces how Cycles 1 through 4 pushed honest All-1,460 10-fold CV from 0.1167 down to 0.1097 once ratio targets, in-fold `soft_tail_guard` splines, pruned Cholesky GPR, and decoupled linear-kernel models compounded.

Before spending Submission 8, comparing test predictions between the All-1,460 Cycle 3 winner (`v6`) and the earlier multi-regime portfolio (`v3_portfolio`) showed 0.0270 log RMSD across `test.csv`, concentrated on anomalous records such as `Id = 2550` (priced at $274,908 by `v6` vs $462,239 by `v3_portfolio`). Blending `0.68 * v6 + 0.32 * v3_portfolio` (`v7`, `pred_log_std = 0.3953` vs `y_train_std = 0.3994`) hedged that partial-sale ambiguity and dropped live Kaggle error to 0.1182, reaching Rank #409 overall (#321 of 4,548 legitimate entries, Top 7.1%).

| Kaggle submission | Pipeline and change | Honest All-1460 CV | Public LB RMSLE | Rank (of 4,636+) |
| :--- | :--- | :---: | :---: | :---: |
| Sub 1 (`v1`) | 1,458 rows, early-stopped base leak into BayesianRidge + `GarageYrBlt` clip | `0.10478` (leaky) | `0.12439` | `#1,590` (Top 33.0% legit) |
| Sub 2 (`v2`) | 1,458 rows, domain cleaning, `boxcox1p`, zero ES leak, GA Regime-Gated | `0.10699` (clean) | `0.12121` | `#895` (Top 17.7% legit) |
| Sub 3 (`v3 All-1460`) | All 1,460 rows, centered PseudoHuber, SLSQP Convex ELO #1 | `0.11669` | `0.11959` | `#556` (Top 10.3% legit) |
| Sub 4 (`v3 Portfolio`) | 55% All-1,460 ELO #1 + 30% v2 GA Regime-Gated + GBDT/ResNet-PLR | `0.11669` | `0.11904` | `#494` (Top 8.9% legit) |
| Sub 5 (`v4 Cycle 1`) | Standalone 4-axis models (`Price/EffSF`, NativeCTR, Cauchy-IRLS, GA); unguarded spline tail | `0.11198` | `0.11923` | `#516` (Top 9.4% legit) |
| Sub 6 (`v5 Cycle 2`) | Tail-guarded clean-slope (`0.11155`) + ResNet-PLR + Box-Cox + SLSQP ELO #1 | `0.11086` | `0.11895` | `#483` (Top 8.7% legit) |
| Sub 7 (`v6 Cycle 3`) | Decoupled tail-guarded linear/kernel + `PPSF` cross-axis (`0.11056`) + Caruana ELO #1 | `0.10977` | `0.11884` | `#471` (Top 8.4% legit) |
| Sub 8 (`v7 Grand Ensemble`) | `0.68 * v6 Cycle 3 + 0.32 * v3 Portfolio` cross-pipeline partial-sale hedge | `0.10977` | **`0.11823`** | **`#409` (Top 7.1% legit)** |

![Live Kaggle House Prices public leaderboard progression across all eight submissions](./assets/kaggle_live_climb.png)

Plotting all eight submissions against December 2026 Kaggle cutoffs shows public error crossing inside the legitimate Top 10% (0.1195) on Submission 3, dipping 22 spots in Cycle 1 before `soft_tail_guard` tamed spline extrapolation, and falling to 0.1182 on Submission 8 for a net climb of 1,181 places (#1,590 to #409).

![Step-by-step replay of all eight live Kaggle submissions from leaky stacker to cross-pipeline ensemble](./assets/anim_kaggle_evolution.gif)

Stepping frame by frame through the eight-submission replay separates the two phases of gain: fixing data-cleaning and early-stopping leaks recovered the first 695 ranks immediately, while ratio targets, smooth `tanh` tail-guarding, and cross-pipeline hedging ground out the remaining 486 ranks inside the top decile.

## What survives contact with an unseen leaderboard

Running the full loop on both the 2,930-row Ames split and Kaggle's blind 1,460-row leaderboard drew a sharp line between apparent and real progress: a 0.1048 local 10-fold CV score collapsed to 0.1244 on the unseen leaderboard when uncleaned year typos hit scaler bounds, base-model early stopping peeked at outer validation folds, and unconstrained linear meta-weights extrapolated past the tree hull. Even with six combination formulas and 130,500 Bradley-Terry duels in the pipeline, catching the `GarageYrBlt = 2207` clip bug and bounding test prediction variance against `train.csv` accounted for more real Kaggle leaderboard gain (0.1244 to 0.1182, +1,181 places) than any single neural or GBDT tweak.

---

### Code and reproducibility

Install the reusable skills plugin with `agy plugin install https://github.com/ArkAung/skills.git` or browse [`github.com/ArkAung/skills`](https://github.com/ArkAung/skills):

- `hill-climb-ml-model`: [`cv_and_ledger.py`](https://github.com/ArkAung/skills/blob/main/skills/hill-climb-ml-model/scripts/cv_and_ledger.py), [`tabular_resnet_plr.py`](https://github.com/ArkAung/skills/blob/main/skills/hill-climb-ml-model/scripts/tabular_resnet_plr.py), [`ensemble_climb.py`](https://github.com/ArkAung/skills/blob/main/skills/hill-climb-ml-model/scripts/ensemble_climb.py), [`genetic_breed.py`](https://github.com/ArkAung/skills/blob/main/skills/hill-climb-ml-model/scripts/genetic_breed.py), [`elo_arena.py`](https://github.com/ArkAung/skills/blob/main/skills/hill-climb-ml-model/scripts/elo_arena.py), and [`oof_diagnostics.py`](https://github.com/ArkAung/skills/blob/main/skills/hill-climb-ml-model/scripts/oof_diagnostics.py).
- `self-evolving-ml-scientist`: [`residual_archaeology.py`](https://github.com/ArkAung/skills/blob/main/skills/self-evolving-ml-scientist/scripts/residual_archaeology.py), [`paradigm_spawner.py`](https://github.com/ArkAung/skills/blob/main/skills/self-evolving-ml-scientist/scripts/paradigm_spawner.py), [`meta_coevolution.py`](https://github.com/ArkAung/skills/blob/main/skills/self-evolving-ml-scientist/scripts/meta_coevolution.py), and [`meta_memory.py`](https://github.com/ArkAung/skills/blob/main/skills/self-evolving-ml-scientist/scripts/meta_memory.py).
