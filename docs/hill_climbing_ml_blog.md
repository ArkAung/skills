# How do you know whether your machine-learning model is actually getting better?

On small tabular datasets, validation scores are easy to push down on paper. Run enough feature ideas, tune hyperparameters long enough, or reshuffle cross-validation folds, and the local metric drops. When that same pipeline meets unseen houses or a live competition test set, those apparent gains often vanish.

This report tracks that gap on two benchmarks: the 2,930-home Ames Housing dataset ([De Cock, 2011](https://doi.org/10.1080/10691898.2011.11889627)) and the [Kaggle House Prices competition](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques). With 2,344 training homes in the local split and 1,460 official rows on Kaggle, one mispriced property or an uncleaned year typo shifts aggregate RMSLE more than changing gradient-boosting libraries.

The goal was to run an iterative loop across decision trees, linear splines, kernel machines, Fourier neural networks, and adaptive ensembles without fooling the validation metric. Every bug or overfit fixed along the way became part of the reusable scripts in [`ArkAung/skills`](https://github.com/ArkAung/skills).

## Locking down validation before running experiments

The quickest way to fake progress on 2,344 rows is to change how you measure. Re-splitting cross-validation folds between runs can shift 5-fold RMSLE by `0.0005`, which is larger than many real modeling gains. Allowing scalers, target encoders, or early stopping to inspect validation folds creates the same illusion while hurting unseen accuracy.

Before training Iteration 0 on the 2,930-home Ames Housing table, I put two constraints in place:

1. A locked 20% holdout set of 586 stratified homes, untouched by feature selection, scaling, ensemble optimization, and model ranking until the end of the Ames study.
2. One frozen 5-fold stratified split saved to `cv_folds.npy` using [`cv_and_ledger.py`](https://github.com/ArkAung/skills/blob/main/skills/hill-climb-ml-model/scripts/cv_and_ledger.py), paired with an automated `KEEP` / `REVERT` gate (`min_delta = 1e-5`, `strong_delta = 4e-4` in the arena runner; `5e-4` default in the library):

```python
min_delta, strong_delta = 1e-5, 4e-4
consistent = is_better(overall, self.best_score, min_delta) and folds_won >= 3
strong_low_var = is_better(overall, self.best_score, strong_delta) and (cv_std <= self.best_std + 5e-4)
decision = "KEEP" if (is_first or consistent or strong_low_var) else "REVERT"
```

Requiring at least 3 of 5 folds to improve prevents two unusual sales inside one fold from carrying a noisier feature set. When I tested PCA coordinates combined with Isolation Forest anomaly scores, mean 5-fold RMSLE dipped slightly, yet only 2 of 5 folds improved and fold standard deviation rose by `+0.0020`. The gate logged `REVERT` and removed those features automatically.

![Animation of 27 hill-climbing iterations showing KEEP breakthroughs vs REVERT dead-ends](./assets/anim_hill_climb.gif)

Across 27 logged hypotheses in `hill_climb_log.csv`, 19 failed the gate. Feature ratios that nudged the overall mean down without cross-fold stability were dropped, leaving only changes from target scaling, domain size totals, model diversity, and regularized blending.

## What an average RMSLE hides on individual homes

Iteration 0 fit default LightGBM directly on raw dollar `SalePrice` and scored `0.12077` 5-fold CV RMSLE (`$23,633` out-of-fold dollar RMSE). Inspecting the largest 5% of out-of-fold errors showed how uneven that average was across price tiers.

Three properties illustrate how errors behaved from Iteration 0 through the later ensemble models:

| Ames house | Physical specs and actual `SalePrice` | Iter 0 raw LightGBM | CatBoost (single) | Huber stacker | GA Regime-Gated Dual |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Row 584 (`BrkSide`) | 334 sq ft, zero basement, `OverallQual=1`, built 1946, no AC: $39,300 | $56,546 (+$17,246) | $44,644 | $47,399 | $40,345 (+$1,045) |
| Row 1413 (`OldTown`) | 2,358 sq ft, `OverallQual=8`, built 1872, no AC, no garage: $122,000 | $204,726 (+$82,726) | $148,597 | $140,076 | $140,491 |
| Row 1112 (`Somerst`) | 2,640 sq ft + 2,036 sq ft basement, `OverallQual=9`, 2006 `Partial`: $405,749 | $478,160 (+$72,411) | $446,277 | $431,874 | $429,759 (+$24,010) |

On Row 584, a 334-square-foot cottage that sold for `$39,300`, raw LightGBM predicted `$56,546`. Under squared dollar loss, a `$17,246` miss barely moves gradient updates relative to a `$70,000` miss on a mansion, even though `$17,246` on a `$39,300` cottage is a 44% relative error (`+0.364` log error). Switching the training target to `log1p(SalePrice)` in Iteration 1 matched tree splits directly to percentage error and cut fold-to-fold standard deviation nearly in half across 4 of 5 folds.

Row 1112 (`$405,749`, `Partial` new build) showed the opposite issue: trees underestimated or overshot steep size and quality slopes near sparse upper-tail observations (`+$72,411` raw error). Pruning 25 noisy property ratios back to five appraisal totals (`TotalSF`, `TotalBath`, `HouseAge`, `RemodAge`, and `TotalPorchSF`) reduced variance across 4 of 5 folds, and blending brought the error down by two-thirds.

Row 1413 (`2,358` sq ft, `OverallQual = 8`, built 1872 in `OldTown`, `$122,000`) resisted every model family. Even the best ensembles stayed above `$140,000` (`$140,491` for the GA blend, `$415` above the Huber stacker at `$140,076`). Standard tabular columns omit structural condition details for an 1872 house with no central air conditioning, no garage, and 205 square feet of low-quality basement finish.

## How five model families behave on the same split

Different model architectures impose distinct functional forms between property attributes and log price:

- Gradient-boosted and oblivious trees (LightGBM, XGBoost, HistGBDT, ExtraTrees, and symmetric oblivious trees in CatBoost; [Prokhorenkova et al., 2018](https://arxiv.org/abs/1706.09516)) partition features into rectangular regions. They capture sharp category interactions well, but approximate continuous size-to-price diagonals with flat steps and cap out at extreme training leaf values.
- Regularized linear models (Ridge, Lasso, ElasticNet, and Huber regression fit on fold-safe Yeo-Johnson + `RobustScaler` features) learn smooth global slopes across square footage and quality, though they miss local neighborhood pockets without manual interaction terms.
- Kernel machines (RBF Support Vector Regression and degree-2 polynomial KernelRidge) weight smooth pairwise distances across homes without axis cuts.
- Periodic neural networks (a 2-block PyTorch Tabular ResNet with Fourier/Periodic numerical embeddings from [Gorishniy et al., 2022](https://arxiv.org/abs/2203.05556), implemented in [`tabular_resnet_plr.py`](https://github.com/ArkAung/skills/blob/main/skills/hill-climb-ml-model/scripts/tabular_resnet_plr.py)) pass continuous variables through learned sine and cosine frequencies before residual linear layers.
- Two-stage residual hybrids fit Huber or ElasticNet regression on inner 4-fold out-of-fold predictions inside each training fold, then fit CatBoost or LightGBM on the linear residuals.

Running 17 contenders on a 2-vCPU runtime uncovered two implementation traps before ensembling even began.

### Two CPU training failures fixed early

First, uncentered targets collapsed LightGBM DART and XGBoost PseudoHuber. A naive LightGBM DART run scored `12.03` CV RMSLE (near predicting zero error on raw `log1p(SalePrice)`) because dropping trees during boosting decays predictions back toward zero faster than new trees rebuild a `12.0` intercept. Later on Kaggle, the same effect sent uncentered XGBoost with `objective="reg:pseudohubererror"` (`huber_slope=0.15`) to `75,128` RMSLE because small initial Hessians far from `12.0` blew up Newton leaf steps. Subtracting the training fold mean `y_mu` (and setting `xgboost_dart_mode=True` or `base_score=0.0`) fixed convergence immediately:

```python
y_mu = float(y_log[tr_idx].mean())
model = lgb.LGBMRegressor(
    boosting_type="dart", xgboost_dart_mode=True, n_estimators=420, learning_rate=0.055, drop_rate=0.08
)
model.fit(X_tr, y_log[tr_idx] - y_mu)
oof_pred[va_idx] = model.predict(X_va) + y_mu
```

Second, passing 43 raw string categoricals into CatBoost with default settings triggered online 4-way CTR hashing (`max_ctr_complexity=4`), taking nearly four minutes for a single 2-seed fit on 2 vCPUs. Moving CatBoost onto the fold-safe Yeo-Johnson plus one-hot matrix cut runtime by over 10x and produced the best standalone score (`0.11297`). For native string combinations on later runs, setting `one_hot_max_size=12` and `max_ctr_complexity=2` kept 10-fold CPU training near 72 seconds:

```python
CatBoostRegressor(
    iterations=900, learning_rate=0.03, depth=5, subsample=0.80,
    rsm=0.50, one_hot_max_size=12, max_ctr_complexity=2, cat_features=cat_cols
)
```

### Why weaker standalone models earn real ensemble weight

CatBoost (`0.11297`) led single models on the locked 5-fold split. When [`ensemble_climb.py`](https://github.com/ArkAung/skills/blob/main/skills/hill-climb-ml-model/scripts/ensemble_climb.py) solved for non-negative SLSQP convex weights, several slower or weaker contenders received nonzero allocations while stronger trees dropped to zero:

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

Seven remaining models received 0.0% SLSQP weight: Ridge, Lasso, ElasticNet, polynomial KernelRidge, HistGBDT, lossguide XGBoost, and ExtraTrees bagging.

![OOF residual diversity heatmap and multi-family optimal convex blend weights](./assets/hill_climb_ensemble.png)

Tuned LightGBM and LightGBM ExtraTrees share `r = 0.952` residual correlation, so XGBoost (`r > 0.90` with both) added little independent signal. `SVR (RBF kernel)` at `0.12259` (`r = 0.831` vs LightGBM) and `PyTorch ResNet-PLR` at `0.11994` (`r = 0.850`) earned `9.7%` and `6.3%` weight because smooth kernel and Fourier boundaries corrected axis-aligned tree overshoots.

SLSQP placed its largest weight (`26.3%`) on the `Huber + CatBoost` residual hybrid (`0.11648`), which sits at `r = 0.9999` with Huber's hyperplane while keeping `r = 0.83` to `0.88` correlation against pure trees. Switching meta-optimization from squared loss to an outlier-resistant Huber stacker cut 5-fold CV from `0.11183` down to `0.11062` and dropped Row 1112's predicted price from `$446,277` to `$431,874`.

## Conditional ensembles across price brackets

A static blend forces identical weights across a `$39,300` cottage (Row 584) and a `$405,749` custom home (Row 1112). To search non-differentiable combination rules where weights depend on the property being predicted, I wrote a Genetic Algorithm breeder in [`genetic_breed.py`](https://github.com/ArkAung/skills/blob/main/skills/hill-climb-ml-model/scripts/genetic_breed.py) spanning six combination formulas:

1. Arithmetic convex linear weighting.
2. Generalized power-mean blending with an evolved exponent `p`.
3. USD-log transform interpolation between dollar space (`expm1`) and log space (`log1p`).
4. Trimmed consensus discarding outlier base predictions per row before averaging.
5. Regime-gated dual-genome blending with a smooth sigmoid threshold over predicted price level.
6. Uncertainty-gated blending shifting weight between tree and linear sub-genomes when tree variance spikes.

I tested evolution in two passes: an open 40-generation run across all six rules (`allowed_modes=[0, 1, 2, 3, 4, 5]`, Huber loss `delta = 0.12`) on full OOF, followed by strict nested 5-fold CV (`32` generations, `pop_size = 50` per outer training fold) for both the unconstrained search and single-rule species (`allowed_modes=[4]`, `[5]`, and `[2]`):

```python
for f in range(5):
  tr, va = folds != f, folds == f
  best_genome, _, _ = evolve_population(
      P_oof[tr], y_log[tr], tree_idx, lin_idx,
      allowed_modes=[4], use_huber_fitness=True, n_gen=32, pop_size=50, seed=42 + f
  )
  nested_oof[va] = eval_genome(best_genome, P_oof[va], tree_idx, lin_idx, cons_oof[va])
```

![Animation of Genetic Algorithm population fitness and paradigm natural selection across 40 generations](./assets/anim_genetic_evolution.gif)

On full OOF, `Trimmed Consensus` captured all 10 elite slots after trailing `Uncertainty-Gated` early on. Inside nested 5-fold CV, however, evolving all six rules simultaneously overfit to `0.1110`, whereas constraining evolution to `Regime-Gated Dual` (`allowed_modes=[4]`) generalized out-of-fold at `0.11023` CV RMSLE and beat every static blend on 4 of 5 folds.

Across all five independently trained folds, the evolved cutoff settled tightly between `log1p = 11.53` and `11.63` (near `$105,200`). Below `$105,200`, the economy sub-genome gave roughly `63%` weight to linear models and linear hybrids (`19.0%` ElasticNet+LightGBM hybrid, `18.9%` Huber+CatBoost hybrid, `9.9%` ElasticNet, `9.1%` Lasso, `6.1%` Huber linear, plus `11.6%` LightGBM ExtraTrees), cutting Row 584 error from `+$17,246` (baseline) and `+$8,099` (Huber stacker) to `+$1,045` (`$40,345`). Above `$105,200`, weights moved to nonlinear trees, Fourier networks, and kernels (`21.8%` CatBoost, `21.7%` Huber+CatBoost hybrid, `11.2%` PyTorch ResNet-PLR, `9.4%` tuned LightGBM, `7.9%` LightGBM ExtraTrees, and `7.6%` SVR), pulling Row 1112 down to `$429,759` (`+$24,010`).

## Slice-by-slice comparison in the ELO arena

A `0.0004` RMSLE difference (`0.11023` vs `0.11062` for the Huber stacker) across 2,344 rows can hinge on two unusual sales. To check consistency across subsets, [`elo_arena.py`](https://github.com/ArkAung/skills/blob/main/skills/hill-climb-ml-model/scripts/elo_arena.py) adapts Bradley-Terry ELO scoring from [LMSYS Chatbot Arena (Chiang et al., 2024)](https://arxiv.org/abs/2403.04132): we draw 300 random 50% out-of-fold subsamples across all 30 clean models and ensembles, score all `130,500` pairwise duels (`30 * 29 / 2 * 300`) by exact RMSLE, and estimate order-invariant ratings with 80-bootstrap 95% confidence intervals (vectorizing exact gradients inside `scipy.optimize` drops runtime under one second).

Because 300 random 50% subsamples of 2,344 rows overlap by about half their data, these duels measure slice consistency instead of 300 independent holdout experiments, which stretches ELO spreads (`2,375` vs `2,190` for `0.0004` RMSLE) and narrows bootstrap CIs relative to disjoint splits.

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

`GA: Regime-Gated Dual` wins `95.7%` of all matches, beating the Huber stacker in `77%` of slices, Rank 2 (`Apex Genetic Super-Ensemble`) in `86%` of slices, and [Caruana greedy](https://www.cs.cornell.edu/~caruana/ctp/ct.papers/caruana.icml04.icdm06long.pdf)/SLSQP convex blends in `97%`.

![Head-to-head pairwise model duel win matrix and price-regime mastery chart](./assets/elo_arena_duels.png)

Across price thirds, the regime-gated blend beats Rank 2 inside the economy, mid-market, and luxury segments separately.

## Results on the locked 586-home holdout

Opening the untouched 20% vault once at the end of the Ames study shifted every model's RMSLE up by about `+0.018` over 5-fold CV because the initial stratified split placed two severe non-market records inside the holdout: a `$12,789` distress sale and a `5,642`-square-foot partial sale that closed at `$160,000`.

The ranking held across both overall holdout and normal-market subsets:

| Untouched holdout slice | Baseline LightGBM | CatBoost (single) | GA Regime-Gated Dual |
| :--- | :---: | :---: | :---: |
| All 586 holdout homes (RMSLE) | 0.13621 | 0.12912 | 0.12819 |
| All 586 holdout homes (RMSE USD) | $24,479 | $22,937 | $23,700 |
| 584 normal sales (excluding 2 extreme sales) | 0.11303 | 0.10457 | 0.10333 |

`GA: Regime-Gated Dual` lowered unseen MAE from `$13,677` to `$12,352`, hit a `$7,445` median error (`R² = 0.9060`), and scored `0.10333` RMSLE on the 584 normal market homes. Notice that single CatBoost achieved lower raw dollar RMSE (`$22,937` vs `$23,700`) while losing on RMSLE (`0.12912` vs `0.12819`), because optimizing log error trades slightly larger dollar errors on sparse high-priced outliers for tighter percentage accuracy on smaller homes.

![Untouched test fit, error compression across every price decile D1 to D10, and dollar error distribution](./assets/hill_climb_diagnostics.png)

Predictions track the `y = x` diagonal closely up to `$500,000`, cutting baseline error spikes across both bottom decile `D1` and top decile `D10`.

## Live Kaggle House Prices competition iterations

Kaggle's live [House Prices competition](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) gives `1,460` official rows in `train.csv` and scores blind predictions on `1,459` rows in `test.csv`. About 88 entries on the public leaderboard below `0.105` (down to `0.0000`) copy answers from public Ames releases instead of predicting from features, putting legitimate Top 10% near `0.1195` and Top 5% near `0.1165`.

Submission 1 (`v1`) followed common Kaggle advice by removing the two `GrLivArea > 4000` partial-sale outliers from `train.csv` (`1,458` rows) and stacking 16 base models with `BayesianRidge`. It scored `0.10478` on local 10-fold CV and crashed to `0.12439` on Kaggle (Rank `#1,590`). Inspecting `test.csv` feature distributions through [`oof_diagnostics.py`](https://github.com/ArkAung/skills/blob/main/skills/hill-climb-ml-model/scripts/oof_diagnostics.py) caught four compounding bugs:

1. Imputing missing `GarageYrBlt` values with `0.0`, paired with a `GarageYrBlt = 2207` typo in `test.csv`, threw 78 test rows onto the `±8.0` Yeo-Johnson clipping ceiling.
2. `OneHotEncoder(min_frequency=3)` dropped rare commercial zoning levels (`MSZoning = C (all)`, 15 test rows), while global mode imputation broke zoning-specific `MSSubClass` and `"Typ"` `Functional` defaults.
3. Passing `(X_va, y_va)` into base-model early stopping across 146-row folds made Level-1 OOF predictions optimistic compared with `test.csv`.
4. Fitting unconstrained `BayesianRidge` on collinear (`r > 0.98`) leaky predictions assigned negative weights and pushed `std(test_pred)` above `std(y_train)`.

Fixing all four bugs on the `1,458`-row split in `v2` (domain NA rules, `boxcox1p(0.15)` with `IQR > 1e-6` guards, zero outer-fold early stopping, and non-negative convex GA) moved CV from leaky `0.10478` to an honest `0.10699` while dropping public LB error from `0.12439` to `0.12121` (`+695` ranks to `#895`).

### Out-of-range test extrapolation on `Id = 2550`

Auditing extreme `test.csv` predictions caught `Id = 2550`, a `5,095`-square-foot partial sale in `Edwards`. Because `v2` excluded both `GrLivArea > 4000` homes from training, its linear and kernel models extrapolated `Id = 2550` to `$953,000`, while tree models stayed near `$575,000`. Restoring all `1,460` official rows (`v3 All-1460`, `0.11669` CV) lowered LB error to `0.11959` (`#556`), and blending it with `v2` (`v3 Portfolio`: `55%` All-1460 SLSQP + `30%` `v2` GA Regime-Gated + diverse GBDT/ResNet-PLR) reached `0.11904` (`#494`).

### Residual archaeology and why Cycle 1 regressed

To systematically map what All-1,460 models still missed, [`residual_archaeology.py`](https://github.com/ArkAung/skills/blob/main/skills/self-evolving-ml-scientist/scripts/residual_archaeology.py) ran adversarial validation (`ROC-AUC = 0.5116`, little covariate shift) and sliced errors by category and decile: the worst `1%` of rows accounted for `30.1%` of total MSE, `CentralAir = N` houses carried `1.75x` average RMSE (`0.212` RMSLE), `SaleCondition = Abnorml` carried `-0.0529` mean residual, and price deciles compressed toward the mean (`D1` `-0.0870`, `D10` `+0.0533`).

Cycle 1 (`v4`) spawned models via [`paradigm_spawner.py`](https://github.com/ArkAung/skills/blob/main/skills/self-evolving-ml-scientist/scripts/paradigm_spawner.py) along four axes: `log(SalePrice / EffectiveSF)` decomposition (cutting target standard deviation by `42%` and removing tree upper ceilings), B-splines with Cauchy-IRLS weights, ordered native-CTR CatBoost (`max_ctr_complexity=2`), and Tukey trimean quantile LightGBM (`0.25*Q25 + 0.50*Q50 + 0.25*Q75`) plus bidirectional hybrids. Combined inside [`meta_coevolution.py`](https://github.com/ArkAung/skills/blob/main/skills/self-evolving-ml-scientist/scripts/meta_coevolution.py), honest All-1,460 10-fold CV fell from `0.11669` to `0.11198`, yet live Kaggle LB rose backward to `0.11923` (`#516`). Logs in [`meta_memory.py`](https://github.com/ArkAung/skills/blob/main/skills/self-evolving-ml-scientist/scripts/meta_memory.py) traced the drop to unguarded fold-cleaned linear splines extrapolating past `$1,033,943` on test outliers.

### Capping linear tails (`v5`, `v6`), pruning Cycle 4, and reaching `0.11810` (`v8`)

Cycle 2 (`v5`) fixed spline extrapolation by compressing large deviations from the bounded tree anchor with a smooth `tanh` bound:

```python
def soft_tail_guard(pred_unbounded: np.ndarray, pred_anchor: np.ndarray, max_dev: float = 0.25) -> np.ndarray:
  diff = np.asarray(pred_unbounded, dtype=float) - np.asarray(pred_anchor, dtype=float)
  scale = max(float(max_dev), 1e-6)
  return np.asarray(pred_anchor, dtype=float) + scale * np.tanh(diff / scale)
```

With `max_dev` selected inside each outer training fold (`0.16`), `soft_tail_guard` lowered the fold-cleaned spline model's honest All-1,460 10-fold CV from `0.1276` to `0.11155`. Adding tail-guarded ResNet-PLR, fold-wise MLE Box-Cox, and seed-bagged CatBoost pushed Cycle 2 (`v5`) to `0.11086` CV and `0.11895` LB (`#483`). Cycle 3 (`v6`) then decoupled tail-guarded Lasso, ElasticNet, RBF SVR, and KernelRidge independently and crossed `Price / EffectiveSF` targets with splines (`PPSF_FoldClean_Guard_SplineLassoSVR`, `0.11056` solo CV), pushing Caruana/SLSQP to `0.10977` honest CV with clean `oof_diagnostics.py` checks (rejecting piecewise tail stretching when only 7 of 10 folds improved) and `0.11884` LB (`#471`).

Cycle 4 inspected rare categories with low-smoothing target encoding (`smoothing = 2.5`) after finding systematic underprediction on `MSZoning = C (all)` (`-0.1206` across 10 train and 15 test rows), `Functional = Maj2` (`-0.0960`), `OverallCond = 3` (`-0.0586`), and `Condition1 = RRAe` (`-0.0613`). It also replaced unit-elasticity `Price / EffectiveSF` (`1.0`) with the learned partial area elasticity (`0.5819` on smooth features, `~0.705` across full fold-0 trees), fit a Huber hedonic baseline (`HedonicIndexDecomposer`, reducing target std from `0.3993` to `0.1372`), ran Cholesky Gaussian Process regression (`fit_predict_gpr_oof` with Matern 3/2 plus dot-product kernels), and tested an 18-neighbor comparable-sales model (`LocalCompAppraiser`). Pooling all 24 Cycle 4 runs without pruning degraded ensemble CV from `0.1098` to `0.1102` because axis-aligned trees struggled on dense hedonic residuals (`0.1158` vs `0.1129`). Greedy nested-CV marginal pruning dropped hedonic trees and the kNN appraiser while keeping Cholesky GPR (`0.1151` solo, `11.3%` weight) and updated ratio splines (`0.1114` solo, `14.8%` weight), trimming CV to `0.1097`.

Before Submission 8, `test.csv` comparisons between All-1,460 (`v6`) and `v3_portfolio` showed a `0.0270` log RMSD split driven by anomalous partial sales like `Id = 2550` (`$274,908` vs `$462,239`). Hedging them at `0.68 * v6 + 0.32 * v3_portfolio` (`v7`, `pred_log_std = 0.3953` vs `y_train_std = 0.3994`) lowered Kaggle Public LB to `0.11823` (Rank `#409`), and early Cycle 5 hedging (`v8`) improved further to `0.10943` CV and `0.11810` Public LB (`#389` overall).

### Parallel TPU v5e-1 and 24-vCPU swarms (`v9`: `0.11798` LB, `#387`)

Training 14 architectures concurrently on Colab TPU v5e-1 via `jax.vmap` alongside 56 models on 24 vCPUs brought the Cycle 6 pool to `70` healthy contenders (`0` dropped) tracked atomically inside the [Live Swarm Monitor](https://arkaung.github.io/skills/#live). Three design changes drove the Cycle 6 drop from `0.10943` CV to `0.10442` CV:

1. **Differentiable oblivious decision trees and kernels on TPU (`NODE` and `Spectral-ARD`)**: Standard deep neural nets (`ResNet-PLR` and `DCNv2`) trailed tree models on 1,460 rows (`0.1155` to `0.1306`). Vectorizing differentiable Oblivious Decision Forests (`fit_predict_neural_oblivious_forest`, 128 trees of depth 5 with SWA) across folds on TPU v5e-1 scored `0.11055` CV (`31.7s`) with only `r = 0.8655` residual correlation against the strongest gradient boosted trees. Bagging `3x10` repeats reached `0.11014` (`TPU_NODE_3x10_Swarm`, `31.1s`) on raw `log1p(Price)` and `0.11084` on tail-guarded elasticity residuals (`Guard_TPU_NODE_3x10_Elast`, `30.5s`). Composite Matern-3/2, RBF, and quadratic/linear ARD LOO-CV kernels with Cauchy IRLS reweighting (`Guard_TPU_SpectralARD_Elast_LOO`, `0.11226`), `3x10` 32-head TabM-PLR (`TPU_TabM_32H_3x10`, `0.11624`), transductive graph regularization (`TPU_Transductive_LapRLS`, `0.11422`), load-balanced Pocket MoE (`TPU_PocketMoE_Swarm`, `0.11498`), and swap-noise denoising autoencoder features (`Guard_TPU_DAE_TabM_SemiSup`, `0.11571`) broadened neural and kernel diversity.
2. **Repeated `3x10`-fold variance reduction and conformal semi-supervised distillation**: On `1,460` rows, a single 10-fold partition leaves noticeable split noise. Averaging `3x10` stratified repeats cut `Guard_Cauchy_SplineLasso` from `0.11040` down to `0.10945` (`Guard_3x10_Cauchy_SplineLasso`), with `Guard_3x10_Elast_Cauchy_Lasso` (`0.10985`), `Guard_3x10_PPSF_Cauchy_Lasso` (`0.10995`), and `Guard_3x10_Cauchy_SplineRidge` (`0.11061`) clustering right behind. For tree paradigms, training a strictly in-fold teacher committee (`CatBoost + FoldClean Ridge + FoldClean ElasticNet`), filtering unlabeled test rows to the bottom `72%` prediction-disagreement quantile inside `EffectiveSF < 4200`, and weighting pseudo-labels with a Gaussian agreement kernel lifted OHE CatBoost from `0.11340` (`5-seed`) to `0.11125` (`SemiSup_3x10_CatBoost_OHE`) and elasticity CatBoost to `0.11137` (`SemiSup_3x10_CatBoost_Elast`).
3. **Marginal orthogonal pruning, NSGA-II Pareto optimization, MAP-Elites QD, and Joint ES**: Instead of blending all 70 contenders uniformly, forward marginal pruning picked six orthogonal models (`0.10700` linear baseline): `Guard_3x10_Cauchy_SplineLasso` (`0.10945`), `TPU_TabM_32H_3x10` (`+0.001372` orthogonal lift despite its `0.11624` solo score), `SemiSup_3x10_CatBoost_Elast` (`+0.000431`), `Hybrid_Fwd_Huber_CB` (`+0.000532`), `SemiSup_3x10_CatBoost_OHE` (`+0.000082`), and `TPU_DiffLOO_ARD_All` (`+0.000031`). On that elite pool, evolutionary search in nested CV outperformed static convex blends: `TPU_JointTailGuard_ES` hit `0.10824` CV, `TPU_NSGA2_Pareto_Elite` hit `0.10737` CV, Cycle 5 winner `Elite_GA: Uncertainty-Gated` reached `0.10605` (down from `0.10648` in Cycle 5), `Elite_TPU_MAPElites` (vectorized 2D quality-diversity grid) reached `0.10489` (`2,683.2` ELO), and `Elite_GA: Regime-Gated Dual` won Rank #1 of `93` contenders with **`0.10442` honest 10-fold CV**, `2,939.1` ELO (`98.59%` duel win rate over `300` subsampled slices), `0.9970` test-vs-train std ratio, `0` diagnostics warnings, and `$226,795` on `Id = 2550`. Submitting it as `v9` (`submission_v9_tpu_swarm.csv`) moved live Kaggle Public LB below `0.11800` to **`0.11798`** (Rank `#387` of `4,629` teams).

![Top 18 Cycle 6 standalone contenders across 24-vCPU and TPU v5e-1 alongside ELO Arena finalists](./assets/tpu_swarm_arena.png)

![Accuracy vs residual diversity Pareto frontier, TPU 2D MAP-Elites QD archive, and Joint Tail-Guard ES weights](./assets/pareto_evolution_dashboard.png)

![Residual archaeology diagnostic pockets and 4-axis paradigm CV progression across cycles](./assets/residual_archaeology_and_paradigms.png)

| Kaggle submission | Pipeline and change | Honest All-1460 CV | Public LB RMSLE | Rank (of 4,629) |
| :--- | :--- | :---: | :---: | :---: |
| Sub 1 (`v1`) | 1,458 rows, early-stopped base leak into BayesianRidge + `GarageYrBlt` clip | `0.10478` (leaky) | `0.12439` | `#1,590` |
| Sub 2 (`v2`) | 1,458 rows, domain cleaning, `boxcox1p`, zero ES leak, GA Regime-Gated | `0.10699` (clean) | `0.12121` | `#895` |
| Sub 3 (`v3 All-1460`) | All 1,460 rows, centered PseudoHuber, SLSQP Convex ELO #1 | `0.11669` | `0.11959` | `#556` |
| Sub 4 (`v3 Portfolio`) | 55% All-1460 ELO #1 + 30% v2 GA Regime-Gated + GBDT/ResNet-PLR | `0.11669` | `0.11904` | `#494` |
| Sub 5 (`v4 Cycle 1`) | Standalone 4-axis models (`Price/EffSF`, NativeCTR, Cauchy-IRLS, GA); unguarded spline tail | `0.11198` | `0.11923` | `#516` |
| Sub 6 (`v5 Cycle 2`) | Tail-guarded clean-slope (`0.11155`) + ResNet-PLR + Box-Cox + SLSQP ELO #1 | `0.11086` | `0.11895` | `#483` |
| Sub 7 (`v6 Cycle 3`) | Decoupled tail-guarded linear/kernel + `PPSF` cross-axis (`0.11056`) + Caruana ELO #1 | `0.10977` | `0.11884` | `#471` |
| Sub 8 (`v7 Grand Ensemble`) | `0.68 * v6 Cycle 3 + 0.32 * v3 Portfolio` cross-pipeline partial-sale hedge | `0.10977` | `0.11823` | `#409` |
| Sub 9 (`v8 Cycle 5`) | Early Cycle 5 evolutionary swarm + portfolio hedge | `0.10943` | `0.11810` | `#389` |
| Sub 10 (`v9 TPU Swarm`) | Cycle 6 `Elite_GA: Regime-Gated Dual` over 6 orthogonal `3x10` TPU/CPU elites | `0.10442` | `0.11798` | `#387` |

![Live Kaggle House Prices public leaderboard progression across live submissions](./assets/kaggle_live_climb.png)

![Step-by-step replay of live Kaggle submissions from leaky stacker to cross-pipeline ensemble](./assets/anim_kaggle_evolution.gif)

Cleaning the `GarageYrBlt = 2207` bug, halting outer-fold early-stopping leakage, and removing unconstrained negative meta-weights drove the first 695-rank jump (`v1` to `v2`), while target ratio/elasticity transforms, `tanh` tail bounds, conformal semi-supervised distillation, `3x10` TPU oblivious forests, and regime-gated meta-evolution earned the subsequent 508 places to `#387`.

## Compute benchmarking: CPU vs GPU vs TPU cost analysis

Running tree ensembles, neural backbones, and dense kernel solves across Colab tiers raises a practical budget question: when does an accelerator save money or wall-clock time over a plain CPU VM? To answer that cleanly, I built a single shared benchmark bundle (`bench_data.npz`, matching our 1,460-row x 558-feature 10-fold Ames pipeline plus a 20,640-row x 24-feature 5-fold California Housing slice and a `1,460 x 16` OOF matrix) and timed all 10 core ML workloads back to back across four isolated Colab runtimes with zero noisy neighbors:

- **CPU High-RAM**: 8-vCPU `AMD EPYC 7B12`, 50.99 GB RAM, measured at `0.26 CU/hr` (`2.6 cents/hr` at `$0.10/CU`).
- **GPU T4**: NVIDIA `Tesla T4` (14.56 GB VRAM) + 2 Xeon vCPUs (12.67 GB RAM), measured at `1.32 CU/hr` (`13.2 cents/hr`, `5.1x` CPU rate).
- **GPU L4**: NVIDIA `L4` (22.03 GB VRAM) + 12 Xeon vCPUs (52.96 GB RAM), measured at `2.73 CU/hr` (`27.3 cents/hr`, `10.5x` CPU rate).
- **TPU v5e-1**: 1 TPU v5e chip + bundled 24-vCPU `AMD EPYC 7B13` host (47.05 GB RAM), measured at `3.43 CU/hr` (`34.3 cents/hr`, `13.2x` CPU rate).

An `A100` provisioning request returned Colab backend `HTTP 503` (capacity unavailable) during the benchmark window, so the numbers below cover the four verified tiers. Each workload records steady-state wall-clock seconds (`steady_s`, excluding first-call XLA compilation where applicable), speedup over 8-vCPU EPYC, and compute cost per run in milli-CU (`mCU`, where `1 mCU = 0.001 CU = 0.01 cents`):

| Workload | CPU `0.26 CU/hr` | GPU T4 `1.32 CU/hr` | GPU L4 `2.73 CU/hr` | TPU v5e-1 `3.43 CU/hr` | Cost Winner | Speed Winner |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `XGBoost Small` (`1.46k x 558`, 10F) | `62.84s` (`4.54 mCU`) | `27.26s` (`2.31x`, `9.99 mCU`) | `16.72s` (`3.76x`, `12.68 mCU`) | `39.32s` (`1.60x`, `37.46 mCU`) | CPU (`4.54 mCU`) | GPU L4 (`16.72s`) |
| `CatBoost Small` (`1.46k x 558`, 10F) | `74.14s` (`5.35 mCU`) | `129.85s` (`0.57x`, `47.61 mCU`) | `84.84s` (`0.87x`, `64.33 mCU`) | `32.15s` (`2.31x`, `30.63 mCU`) | CPU (`5.35 mCU`) | TPU host (`32.15s`) |
| `XGBoost Medium` (`20.6k x 24`, 5F) | `9.93s` (`0.72 mCU`) | `9.97s` (`1.00x`, `3.66 mCU`) | `7.98s` (`1.24x`, `6.05 mCU`) | `5.90s` (`1.68x`, `5.62 mCU`) | CPU (`0.72 mCU`) | TPU host (`5.90s`) |
| `CatBoost Medium` (`20.6k x 24`, 5F) | `14.57s` (`1.05 mCU`) | `62.81s` (`0.23x`, `23.03 mCU`) | `41.93s` (`0.35x`, `31.80 mCU`) | `9.57s` (`1.52x`, `9.11 mCU`) | CPU (`1.05 mCU`) | TPU host (`9.57s`) |
| `PyTorch DCNv2 Small` (`1.46k x 558`, `bs=64`) | `51.41s` (`3.71 mCU`) | `63.77s` (`0.81x`, `23.38 mCU`) | `65.50s` (`0.79x`, `49.67 mCU`) | `n/a` (CPU torch only) | CPU (`3.71 mCU`) | CPU (`51.41s`) |
| `PyTorch DCNv2 Med` (`20.6k x 24`, `bs=256`) | `75.03s` (`5.42 mCU`) | `58.01s` (`1.29x`, `21.27 mCU`) | `59.00s` (`1.27x`, `44.74 mCU`) | `n/a` (CPU torch only) | CPU (`5.42 mCU`) | GPU T4 (`58.01s`) |
| `JAX NODE Forest` (128 trees, 10F) | `34.23s` (`2.47 mCU`) | `9.38s` (`3.65x`, `3.44 mCU`) | `5.80s` (`5.91x`, `4.40 mCU`) | `7.04s` (`4.86x`, `6.71 mCU`) | CPU (`2.47 mCU`) | GPU L4 (`5.80s`) |
| `JAX TabM-16H SWA` (`1.46k x 558`, 10F) | `238.28s` (`17.21 mCU`) | `35.82s` (`6.65x`, `13.14 mCU`) | `38.84s` (`6.13x`, `29.45 mCU`) | `22.98s` (`10.37x`, `21.89 mCU`) | GPU T4 (`13.14 mCU`) | TPU v5e-1 (`22.98s`) |
| `JAX Spectral-ARD` (`1314x1314` Chol, 10F) | `180.94s` (`13.07 mCU`) | `13.14s` (`13.77x`, `4.82 mCU`) | `6.25s` (`28.95x`, `4.74 mCU`) | `1.66s` (`108.76x`, `1.59 mCU`) | TPU v5e-1 (`1.59 mCU`) | TPU v5e-1 (`1.66s`) |
| `JAX MAP-Elites QD` (50g x 128pop, 10F) | `5.45s` (`0.39 mCU`) | `6.41s` (`0.85x`, `2.35 mCU`) | `4.28s` (`1.27x`, `3.24 mCU`) | `3.80s` (`1.44x`, `3.62 mCU`) | CPU (`0.39 mCU`) | TPU v5e-1 (`3.80s`) |

Note on methodology: CPU `JAX Spectral-ARD` timed 2 warm folds (`18.09s/fold` plus `2.05s` XLA compile) and scaled linearly to 10 folds (`180.94s`), while T4, L4, and TPU v5e-1 executed all 10 folds end to end (`CV = 0.128414` to `0.128416`). `Torch/XLA` was skipped on TPU v5e-1 because JAX owns the Swarm neural stack there.

![CPU vs GPU vs TPU v5e-1 speed and compute cost benchmark](./assets/compute_cost_benchmark.png)

Four clear routing crossovers emerge from the suite totals:

1. **Small and medium GBDTs under 25k rows and small-batch PyTorch belong on CPU**: The 8-vCPU EPYC instance wins cost per run on every GBDT task (`11.66 mCU` total across all 4 GBDT workloads over `161.49s`), while T4 (`84.29 mCU`, `229.89s`) and L4 (`114.87 mCU`, `151.47s`) spend `7.2x` to `9.9x` more CU. On `CatBoost`, CUDA tree-building overhead makes T4 (`129.85s` small, `62.81s` medium) and L4 (`84.84s`, `41.93s`) slower than plain CPU (`74.14s`, `14.57s`). Even `PyTorch DCNv2` with `batch_size=64` on 1,460 rows ran faster on CPU (`51.41s`) than on T4 (`63.77s`) or L4 (`65.50s`), only flipping to an accelerator advantage once batch size grew to `256` on 20,640 rows (`58.01s` T4 vs `75.03s` CPU).
2. **GPU T4 is the cheapest runtime for vectorized JAX neural sweeps**: On `JAX TabM-16H SWA`, T4 cuts runtime `6.65x` (`35.82s` vs `238.28s`) and beats CPU on dollar cost (`13.14 mCU` vs `17.21 mCU`, `1.31x` cheaper). Across the full 4-model JAX swarm suite (`NODE + TabM-16H + Spectral-ARD + MAP-Elites`), T4 finishes in `64.76s` steady (`76.83s` cold) for `23.74 mCU` (`0.24 cents`), beating CPU (`458.90s`, `33.14 mCU`) on both speed (`7.1x` faster) and price (`28%` cheaper).
3. **TPU v5e-1 dominates dense Cholesky linear algebra and bundled-host throughput**: On `1,314 x 1,314` `JAX Spectral-ARD` Cholesky solves, TPU v5e-1 finishes 10 warm folds in `1.66s` (`108.76x` faster than CPU and `8.24x` cheaper at `1.59 mCU` vs CPU `13.07 mCU`, L4 `4.74 mCU`, and T4 `4.82 mCU`). First-call XLA compilation adds `30.50s` (`32.16s` cold), so TPU pays off once amortized across multi-fold CV or evolutionary sweeps. Across the 4-model JAX swarm, TPU v5e-1 is the fastest runtime (`35.48s` steady, `12.9x` faster than CPU) at nearly identical cost (`33.80 mCU` vs CPU `33.14 mCU`). Better still, its bundled 24-vCPU `AMD EPYC 7B13` host runs CatBoost (`32.15s` small, `9.57s` medium) and XGBoost Medium (`5.90s`) concurrently at zero extra CU burn while JAX drives the TPU chip.
4. **GPU L4 is a speed-and-VRAM bridge when cost is secondary**: L4 posts the fastest wall-clock times on `XGBoost Small` (`16.72s`, `3.76x` vs CPU) and `JAX NODE` (`5.80s`, `5.91x`) while offering `22.03 GB` VRAM above T4's `14.56 GB`. At `2.73 CU/hr`, though, its 4-model JAX swarm cost (`41.83 mCU`) trails both T4 (`23.74 mCU`) and TPU v5e-1 (`33.80 mCU`).

## Lessons across Ames and Kaggle

Four patterns showed up across both the 2,930-home Ames split and Kaggle's blind test file:

1. Local CV, an internal holdout, and a live competition set expose distinct failure modes. Local CV missed early-stopping leakage and collinear meta-variance; the internal holdout (`+0.018` shift) tested extreme distress sales under the same schema; Kaggle's test set broke uncleaned `GarageYrBlt = 2207` typos, rare `MSZoning` categories, and out-of-range `Id = 2550` splines.
2. Data hygiene and extrapolation bounds beat model architecture swaps on 1,460 rows. Fixing imputations, keeping prediction standard deviation below `std(y_train)`, and bounding linear deviations with `soft_tail_guard` delivered larger LB gains (`0.12439` down to `0.11798`) than swapping tree libraries.
3. Unpruned hypotheses add noise, while orthogonal marginal selection finds hidden helpers. Cycle 1 failed on LB because splines extrapolated past `$1M`, and Cycle 4 degraded ensemble CV until marginal nested-CV selection removed hedonic trees and kNN comparables. In Cycle 6, forwarding only six orthogonal elites dropped `TPU_TabM_32H_3x10` (`0.11624` solo CV) into the ensemble for a `+0.001372` orthogonal lift.
4. Once leakage and tails are controlled, combining trees, Cauchy-weighted `3x10` splines, Spectral-ARD kernels, conformal semi-supervised CatBoost, and TPU oblivious neural forests with regime-conditioned weights consistently lowers error across slices.

### Code and reproducibility

Install the skills plugin via `agy plugin install https://github.com/ArkAung/skills.git` or browse [`github.com/ArkAung/skills`](https://github.com/ArkAung/skills):

- `hill-climb-ml-model`: [`cv_and_ledger.py`](https://github.com/ArkAung/skills/blob/main/skills/hill-climb-ml-model/scripts/cv_and_ledger.py), [`tabular_resnet_plr.py`](https://github.com/ArkAung/skills/blob/main/skills/hill-climb-ml-model/scripts/tabular_resnet_plr.py), [`ensemble_climb.py`](https://github.com/ArkAung/skills/blob/main/skills/hill-climb-ml-model/scripts/ensemble_climb.py), [`genetic_breed.py`](https://github.com/ArkAung/skills/blob/main/skills/hill-climb-ml-model/scripts/genetic_breed.py), [`elo_arena.py`](https://github.com/ArkAung/skills/blob/main/skills/hill-climb-ml-model/scripts/elo_arena.py), and [`oof_diagnostics.py`](https://github.com/ArkAung/skills/blob/main/skills/hill-climb-ml-model/scripts/oof_diagnostics.py).
- `self-evolving-ml-scientist`: [`residual_archaeology.py`](https://github.com/ArkAung/skills/blob/main/skills/self-evolving-ml-scientist/scripts/residual_archaeology.py), [`paradigm_spawner.py`](https://github.com/ArkAung/skills/blob/main/skills/self-evolving-ml-scientist/scripts/paradigm_spawner.py), [`meta_coevolution.py`](https://github.com/ArkAung/skills/blob/main/skills/self-evolving-ml-scientist/scripts/meta_coevolution.py), [`meta_memory.py`](https://github.com/ArkAung/skills/blob/main/skills/self-evolving-ml-scientist/scripts/meta_memory.py), [`tpu_swarm_scientist.py`](https://github.com/ArkAung/skills/blob/main/skills/self-evolving-ml-scientist/scripts/tpu_swarm_scientist.py), and [`live_telemetry.py`](https://github.com/ArkAung/skills/blob/main/skills/self-evolving-ml-scientist/scripts/live_telemetry.py).
