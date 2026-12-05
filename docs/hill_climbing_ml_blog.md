# How do you know whether your machine-learning model is actually getting better?

On small, noisy tabular datasets, improving a machine-learning model is deceptively easy—at least on paper. Run enough feature ideas, tweak a few hyperparameters, or re-split your cross-validation folds, and your validation score will almost always drift downward. Yet when that same pipeline meets genuinely unseen data or a live competition leaderboard, those hard-won gains often evaporate overnight.

This article documents an investigation into that gap using the 2,930-home Ames Housing dataset ([De Cock, 2011](https://doi.org/10.1080/10691898.2011.11889627)) and the [Kaggle House Prices competition](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques). With only 2,344 training properties in the local benchmark—and just 1,460 official rows on Kaggle—even a single badly predicted house or an uncleaned year typo can swing overall error more than switching gradient-boosting libraries.

The central question is simple: **how can we build an iterative experimentation loop that discovers genuinely stronger models—across trees, linear splines, kernel machines, Fourier neural networks, and adaptive ensembles—without fooling itself along the way?** Every failure along that road turned a quick benchmarking script into the automated validation and model-evolution toolkit in [`ArkAung/skills`](https://github.com/ArkAung/skills).

---

## Before improving a model, learn to trust your measurements

The fastest way to manufacture fake progress on 2,344 rows is to change how you measure. Re-splitting cross-validation folds between experiments can manufacture `0.0005` RMSLE out of thin air—more than many genuine modeling improvements deliver. Worse still, when preprocessing scalers, target encoders, or early-stopping checkpoints peek across fold boundaries, validation scores fall even as out-of-sample generalization degrades.

Before training Iteration 0 on the 2,930-home Ames Housing file, I locked down two experimental guardrails:

1. **An untouched 20% holdout vault**: I carved off a stratified 586-home test set at the very beginning and blocked every feature test, scaling choice, ensemble search, and ranking comparison from touching it until the entire investigation finished.
2. **One frozen 5-fold split and an automated `KEEP` / `REVERT` gate**: The remaining 2,344 homes went into a single 5-fold stratified split persisted at `cv_folds.npy` via [`cv_and_ledger.py`](https://github.com/ArkAung/skills/blob/main/skills/hill-climb-ml-model/scripts/cv_and_ledger.py). Every new hypothesis had to clear a two-condition acceptance gate (`min_delta = 1e-5`, `strong_delta = 4e-4` in the arena runner; `5e-4` default in the library) before entering the active pipeline:

```python
min_delta, strong_delta = 1e-5, 4e-4
consistent = is_better(overall, self.best_score, min_delta) and folds_won >= 3
strong_low_var = is_better(overall, self.best_score, strong_delta) and (cv_std <= self.best_std + 5e-4)
decision = "KEEP" if (is_first or consistent or strong_low_var) else "REVERT"
```

Why insist on winning at least 3 of 5 folds rather than simply picking whichever change lowers mean CV? On a small dataset, a single lucky fold containing two unusual sales can pull the five-fold average down while making the model noisier everywhere else. That is exactly what happened when I tested PCA coordinates paired with Isolation Forest anomaly scores: mean 5-fold RMSLE nudged downward, yet the model improved on only 2 of 5 folds and pushed fold-to-fold standard deviation up by `+0.0020`. The gate automatically logged `REVERT` and stripped those features back out.

![Animation of 27 hill-climbing iterations showing KEEP breakthroughs vs REVERT dead-ends](./assets/anim_hill_climb.gif)

Across 27 logged hypotheses in `hill_climb_log.csv`, 19 were rejected. The flat runs of gray X markers in the replay above show how often plausible feature engineering improves an average slightly at the cost of fold instability, while true progress arrives in sharp steps only when target alignment, clean domain totals, model diversity, and robust ensembling clear the 3-of-5 fold bar.

Once the measurements were trustworthy, we could finally look closely at what our baseline model was getting wrong—and why a seemingly decent average score can conceal serious failures on real houses.

---

## Why a good average score can hide terrible predictions

Iteration 0 fit a clean default LightGBM model directly on raw dollar `SalePrice` and logged `0.12077` 5-fold CV RMSLE (`$23,633` out-of-fold dollar RMSE). On paper, that looks like a solid starting baseline. Pulling the worst 5% of out-of-fold residuals told a very different story.

To keep error analysis concrete rather than abstract, I tracked three real houses from Iteration 0 through every later paradigm (the table below previews how later models fared on the exact same properties):

| Ames house | Physical specs and actual `SalePrice` | Iter 0 raw LightGBM | CatBoost (single) | Huber stacker | GA Regime-Gated Dual |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Row 584 (`BrkSide`) | 334 sq ft, zero basement, `OverallQual=1`, built 1946, no AC: $39,300 | $56,546 (+$17,246) | $44,644 | $47,399 | $40,345 (+$1,045) |
| Row 1413 (`OldTown`) | 2,358 sq ft, `OverallQual=8`, built 1872, no AC, no garage: $122,000 | $204,726 (+$82,726) | $148,597 | $140,076 | $140,491 |
| Row 1112 (`Somerst`) | 2,640 sq ft + 2,036 sq ft basement, `OverallQual=9`, 2006 `Partial`: $405,749 | $478,160 (+$72,411) | $446,277 | $431,874 | $429,759 (+$24,010) |

Each house exposed a distinct failure mode that an aggregate RMSLE hides:

- **Row 584 (relative error on low-priced homes)**: On a 334-square-foot cottage worth `$39,300`, raw LightGBM predicted `$56,546`. Because squared dollar error treats a `$17,246` miss as negligible compared with a `$70,000` miss on a mansion, the raw-target tree barely bothered fitting the bottom tail—even though `$17,246` on a `$39,300` home is a massive **44% relative overshoot** (`+0.364` log error). Switching the training target to `log1p(SalePrice)` in Iteration 1 aligned gradient updates directly with percentage error, cutting fold-to-fold standard deviation nearly in half across 4 of 5 folds.
- **Row 1112 (luxury-tail stiffness)**: On an upper-tier `Partial` new build worth `$405,749`, raw LightGBM overshot by `$72,411`. Trees struggle to extrapolate smoothly along steep size-and-quality gradients at the sparse top of the price distribution; pruning 25 noisy property ratios back down to five clean appraisal totals (`TotalSF`, `TotalBath`, `HouseAge`, `RemodAge`, and `TotalPorchSF`) reduced variance across 4 of 5 folds before multi-model blending cut that miss by two-thirds.
- **Row 1413 (structural blind spots in tabular features)**: Unlike the other two properties, Row 1413 resisted *every* model family in the entire study. A 2,358-square-foot house with `OverallQual = 8` in `OldTown` kept every prediction above `$140,000` (`$140,491` for the final GA, `$415` behind the Huber stacker at `$140,076`). Standard tabular columns cannot easily price the compound discount of an 1872 antique with no central air conditioning, no garage, and 205 square feet of low-quality finish selling for `$122,000`—reminding us that some errors reflect missing physical context, not missing hyperparameters.

Recognizing that tree splits struggled with smooth size slopes on Row 584 and Row 1112 raised a natural question: **if axis-aligned decision trees make systematic errors on continuous price gradients, what happens when we pit fundamentally different model families against the exact same locked folds?**

---

## Why different models make different mistakes

Every model family imposes a different geometric assumption—its **inductive bias**—on the relationship between house features and log price:

- **Gradient-boosted and oblivious trees** (LightGBM, XGBoost, HistGBDT, ExtraTrees, and symmetric oblivious trees in CatBoost; [Prokhorenkova et al., 2018](https://arxiv.org/abs/1706.09516)) carve feature space into rectangular, axis-aligned step functions. Those "tree staircases" capture sharp thresholds and categorical interactions naturally, yet approximate smooth diagonal size-versus-price trends with flat steps and cap out at extreme training leaves.
- **Regularized linear models** (Ridge, Lasso, ElasticNet, and outlier-resistant Huber regression on fold-safe Yeo-Johnson + `RobustScaler` features) fit smooth global hyperplanes. They preserve continuous extrapolation along square footage and quality, though they cannot easily carve out localized neighborhood exceptions without explicit interactions.
- **Kernel machines** (RBF Support Vector Regression and degree-2 polynomial KernelRidge) measure smooth pairwise similarity across houses without rectangular axis cuts.
- **Periodic neural networks** (a 2-block PyTorch Tabular ResNet with Fourier/Periodic numerical embeddings from [Gorishniy et al., 2022](https://arxiv.org/abs/2203.05556), implemented in [`tabular_resnet_plr.py`](https://github.com/ArkAung/skills/blob/main/skills/hill-climb-ml-model/scripts/tabular_resnet_plr.py)) project continuous inputs onto learned sine and cosine frequencies before residual linear layers, letting a neural network resolve sharp continuous thresholds smoothly rather than collapsing into low-frequency oversmoothing.
- **Two-stage residual hybrids** first fit a global Huber or ElasticNet hyperplane strictly on inner 4-fold out-of-fold predictions inside each training fold, then train CatBoost or LightGBM solely on the remaining nonlinear residuals.

Before comparing accuracy across all 17 engineered-feature contenders on the locked 5-fold split, running them on a 2-vCPU Colab runtime surfaced two concrete implementation failures that are easy to miss until a pipeline breaks silently:

### Two CPU pitfalls that broke training before any ensemble ran

1. **Uncentered targets collapsing LightGBM DART (and XGBoost PseudoHuber)**: My first LightGBM DART run returned `12.03` CV RMSLE—nearly identical to the mean of `log1p(SalePrice)`. Because DART drops trees stochastically during boosting, training on an uncentered target around `12.0` caused dropout shrinkage to decay predictions back toward zero faster than new trees rebuilt the intercept. Later during live Kaggle experiments, the exact same mechanism blew up XGBoost with `objective="reg:pseudohubererror"` (`huber_slope=0.15`) to `75,128` RMSLE because tiny initial Hessians far from the `12.0` target mean exploded Newton leaf steps. Subtracting each training fold's mean `y_mu` (and setting `xgboost_dart_mode=True` or `base_score=0.0`) restored clean convergence immediately:

```python
y_mu = float(y_log[tr_idx].mean())
model = lgb.LGBMRegressor(
    boosting_type="dart", xgboost_dart_mode=True, n_estimators=420, learning_rate=0.055, drop_rate=0.08
)
model.fit(X_tr, y_log[tr_idx] - y_mu)
oof_pred[va_idx] = model.predict(X_va) + y_mu
```

2. **CatBoost stalling on 43 raw string categoricals on 2 vCPUs**: Feeding all 43 string columns directly into CatBoost with default settings triggered online 4-way CTR hashing (`max_ctr_complexity=4`), burning nearly four minutes for one 2-seed fit. Moving CatBoost onto the precomputed fold-safe Yeo-Johnson + one-hot matrix cut runtime by more than 10x and produced the strongest standalone contender (`0.11297`). Later Kaggle runs confirmed that when native ordered string combinations are helpful, capping `one_hot_max_size=12` and `max_ctr_complexity=2` yields brisk 72-second 10-fold fits on CPU:

```python
CatBoostRegressor(
    iterations=900, learning_rate=0.03, depth=5, subsample=0.80,
    rsm=0.50, one_hot_max_size=12, max_ctr_complexity=2, cat_features=cat_cols
)
```

### Why weaker standalone models survive inside a convex blend

With every contender trained cleanly on the identical 5-fold split, symmetric oblivious trees (CatBoost) led standalone performance at `0.11297` CV RMSLE. Yet when [`ensemble_climb.py`](https://github.com/ArkAung/skills/blob/main/skills/hill-climb-ml-model/scripts/ensemble_climb.py) optimized non-negative convex weights (SLSQP), models with substantially worse standalone CV earned real weight while stronger trees were zeroed out:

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

*(Seven additional contenders received 0.0% SLSQP weight and are omitted above: Ridge, Lasso, ElasticNet, polynomial KernelRidge, HistGBDT, lossguide XGBoost, and ExtraTrees bagging.)*

![OOF residual diversity heatmap and multi-family optimal convex blend weights](./assets/hill_climb_ensemble.png)

Why did `SVR (RBF kernel)` at `0.12259` and `PyTorch ResNet-PLR` at `0.11994` take `9.7%` and `6.3%` weight ahead of `XGBoost (Depthwise 2-seed)` at `0.11536`? Panel A above reveals the geometry: tuned LightGBM and LightGBM ExtraTrees make almost the same mistakes (`r = 0.952` residual correlation), so adding another GBDT mainly duplicates errors the ensemble already has. SVR (`r = 0.831` vs LightGBM) and ResNet-PLR (`r = 0.850`), by contrast, make genuinely different errors—their smooth kernel and Fourier boundaries compensate where axis-aligned splits overshoot.

Even more striking is why SLSQP assigned its single largest weight (`26.3%`) to the `Huber + CatBoost` residual hybrid (`0.11648` standalone) while giving standalone Huber linear `0.0%`: the residual hybrid shared `r = 0.9999` correlation with Huber's global hyperplane while sitting at `r = 0.83` to `0.88` against pure GBDTs, delivering both linear regularization and nonlinear tree corrections in one package. Replacing L2 meta-optimization with an outlier-resistant Huber stacker dropped 5-fold CV further from `0.11183` (SLSQP) to `0.11062`, pulling Row 1112 down from `$446,277` (single CatBoost) to `$431,874`.

If different model families make complementary mistakes, combining them clearly helps. Yet a conventional ensemble still relies on one fixed recipe of weights across the entire market. Why should the exact same combination that stabilizes a `$39,300` cottage also be optimal for a `$405,749` luxury build?

---

## What if the best model depends on the type of house?

Consider our two earlier edge cases side by side: `$39,300` Row 584 (`BrkSide`) and `$405,749` Row 1112 (`Somerst`). The small cottage suffers heavily from tree leaf overshooting, where a stiff global linear slope helps keep predictions grounded. The luxury custom build sits in a sparse upper tail dominated by nonlinear interactions between total square footage, basement finish, and high quality—where flexible trees, kernels, and Fourier networks carry far more nuance than a single hyperplane.

Rather than forcing one static blend across both regimes, could we learn **conditional combination rules** that shift model weights depending on the property being predicted?

Because regime thresholds, power means, and disagreement gates are non-convex and non-differentiable with respect to standard simplex solvers, I implemented a **Genetic Algorithm multi-paradigm breeder** in [`genetic_breed.py`](https://github.com/ArkAung/skills/blob/main/skills/hill-climb-ml-model/scripts/genetic_breed.py) to search across six distinct combination formulas:

1. **Arithmetic Blend**: standard convex linear weighting.
2. **Generalized Power-Mean**: convex weights with an evolvable exponent `p` blending arithmetic, geometric, and harmonic averages.
3. **USD-Log Transform Hybrid**: interpolates predictions directly in dollar space vs log space (`expm1` / `log1p`).
4. **Trimmed Outlier-Resistant Consensus**: discards extreme per-row predictions before averaging the consensus core.
5. **Regime-Gated Dual-Genome**: evolves two separate weight vectors separated by a smooth sigmoid threshold over predicted price level.
6. **Uncertainty-Gated Disagreement Blend**: shifts weight dynamically between tree and linear sub-genomes whenever tree predictions disagree strongly on a row.

I ran the evolutionary search in two deliberate stages. First, an unconstrained 40-generation exploratory run across all six formulas (`allowed_modes=[0, 1, 2, 3, 4, 5]`, Huber loss `delta = 0.12`) watched how the strategies competed on the full OOF matrix. Second, because evolving flexible gates across all 2,344 rows at once risks meta-overfitting, I evaluated both the open multi-paradigm search and isolated single-paradigm species (`allowed_modes=[4]`, `[5]`, and `[2]`) strictly inside **nested 5-fold CV** (`32` generations, `pop_size = 50` per outer training fold):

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

Comparing the unconstrained replay above with strict nested CV exposed an instructive contrast. On full OOF, `Uncertainty-Gated` led early generations before `Trimmed Consensus` swept all 10 elite slots. Yet inside nested folds, the unconstrained multi-paradigm breeder slipped to `0.1110` OOF RMSLE due to higher search degrees of freedom, while locking evolution to `Regime-Gated Dual` (`allowed_modes=[4]`) transferred best out-of-fold at **`0.11023` CV RMSLE**—winning 4 of 5 folds over every static blend and Huber stacker.

Inspecting the five independently evolved fold genomes explained why that rule transferred so reliably. Across all five folds, the learned sigmoid threshold converged tightly between `log1p = 11.53` and `11.63`—a mean cutoff near **`$105,200`**, separating budget/distressed cottages from standard and luxury homes:

- **Below `$105,200` (economy sub-genome)**: The algorithm allocated roughly `63%` of its total weight to linear models and linear-residual hybrids (`19.0%` ElasticNet+LightGBM hybrid, `18.9%` Huber+CatBoost hybrid, `9.9%` ElasticNet, `9.1%` Lasso, `6.1%` Huber linear, plus `11.6%` LightGBM ExtraTrees), constraining leaf overshoots and cutting Row 584 error from `+$17,246` (baseline) and `+$8,099` (Huber stacker) down to just **`+$1,045`** (`$40,345`).
- **Above `$105,200` (upper-tier sub-genome)**: Weight shifted toward nonlinear trees, Fourier embeddings, and kernels (`21.8%` CatBoost, `21.7%` Huber+CatBoost hybrid, `11.2%` PyTorch ResNet-PLR, `9.4%` tuned LightGBM, `7.9%` LightGBM ExtraTrees, and `7.6%` SVR), bringing Row 1112 down further to `$429,759` (`+$24,010`).

In short, the genetic algorithm did not merely find slightly sharper global weights—it independently discovered that linear anchoring and nonlinear flexibility belong to different price regimes. Still, a `0.0004` RMSLE edge (`0.11023` vs `0.11062` for the Huber stacker) is small enough that two unusual houses could swing it. How could we test whether `Regime-Gated Dual` wins consistently across market slices rather than riding a lucky outlier?

---

## How can we compare models beyond a single score?

Aggregate RMSLE collapses 2,344 predictions into one average, which means a single dramatic error or lucky hit on a high-leverage outlier can outweigh dozens of modest improvements across ordinary homes. To measure **slice-by-slice consistency** across all 30 clean base models, stackers, and evolved combinations, I built a tournament arena in [`elo_arena.py`](https://github.com/ArkAung/skills/blob/main/skills/hill-climb-ml-model/scripts/elo_arena.py) inspired by [LMSYS Chatbot Arena (Chiang et al., 2024)](https://arxiv.org/abs/2403.04132).

In each tournament match, we draw a random 50% subsample of out-of-fold houses and evaluate every pair of models head-to-head on exact RMSLE—asking simply *"which model beats the other on this slice of the market?"* Repeating that across 300 random 50% subsamples produces `130,500` pairwise comparisons (`30 * 29 / 2 * 300`), from which we fit order-invariant Bradley-Terry maximum likelihood ratings centered at `1500` along with 80-bootstrap 95% confidence intervals (vectorizing the exact gradient inside `scipy.optimize` reduced bootstrap runtime from two minutes to under one second).

![Bar-chart race animation of models climbing and falling in the ELO Model Duel Arena](./assets/anim_elo_arena.gif)

An important statistical caveat is essential here: **130,500 pairwise duels across 300 overlapping 50% subsamples of 2,344 rows are not 130,500 independent statistical experiments.** Because the subsamples share roughly half their rows on average, paired subsampling specifically measures **dominance consistency across dataset slices**—exaggerating ELO rating gaps (`2,375` vs `2,190` for a `0.0004` RMSLE difference) and yielding tighter bootstrap intervals than 300 disjoint holdout draws would.

| Arena rank | Contender | Family | ELO rating (95% CI) | Overall win rate | 5-fold CV RMSLE |
| :---: | :--- | :--- | :---: | :---: | :---: |
| 1 | GA-Evolved: Regime-Gated Dual | Genetic Evolved | 2,375 [2329, 2445] | 95.7% | 0.11023 |
| 2 | Apex Genetic Super-Ensemble | Super-Ensemble | 2,230 [2190, 2289] | 91.4% | 0.11061 |
| 3 | Stacker: Huber Robust | Stacker | 2,190 [2154, 2240] | 89.9% | 0.11062 |
| 7 | Ensemble: SLSQP Convex | Ensemble | 1,846 [1819, 1879] | 73.5% | 0.11183 |
| 13 | CatBoost (Oblivious 2-seed) | GBDT | 1,617 [1590, 1643] | 59.1% | 0.11297 |
| 27 | PyTorch ResNet-PLR | Deep Learning | 1,013 [978, 1044] | 17.5% | 0.11994 |
| 28 | Baseline LightGBM (raw) | Baseline | 969 [915, 1011] | 15.1% | 0.12077 |

Even with that caveat in mind, the directional signal is clear: `GA: Regime-Gated Dual` achieves a `95.7%` overall win rate, outscoring the Huber stacker in `77%` of subsamples and [Caruana greedy](https://www.cs.cornell.edu/~caruana/ctp/ct.papers/caruana.icml04.icdm06long.pdf)/SLSQP convex blends in `97%`.

![Head-to-head pairwise model duel win matrix and price-regime mastery chart](./assets/elo_arena_duels.png)

Panel B above adds why that consistency held up: `GA: Regime-Gated Dual` beats Rank 2 (`Apex Genetic Super-Ensemble`) in `86%` of subsamples and wins across economy, mid-market, and luxury price thirds alike rather than sacrificing one segment of the market for another.

Still, every number reported so far—including nested CV and ELO slice duels—came from recycling the same 2,344 training rows. The real moment of truth sat untouched inside the 586-home holdout vault.

---

## Does the improvement survive genuinely unseen data?

When I unlocked the 586-home vault once at the end of the Ames study, every model's RMSLE jumped upward by roughly `+0.018` relative to 5-fold CV. That jump was not overfitting; it happened because the initial 20% stratified split trapped Ames Housing's two harshest non-market records inside the vault—a `$12,789` distress sale and a `5,642`-square-foot partial sale that closed at `$160,000`.

Even under that tough split, the progression held cleanly from baseline to single champion to evolved ensemble:

| Untouched holdout slice | Baseline LightGBM | CatBoost (single) | GA Regime-Gated Dual |
| :--- | :---: | :---: | :---: |
| All 586 holdout homes (RMSLE) | 0.13621 | 0.12912 | 0.12819 |
| All 586 holdout homes (RMSE USD) | $24,479 | $22,937 | $23,700 |
| 584 normal sales (excluding 2 extreme sales) | 0.11303 | 0.10457 | 0.10333 |

Across all 586 unseen homes, `GA: Regime-Gated Dual` lowered MAE from `$13,677` down to `$12,352`, reached a `$7,445` median dollar error (`R² = 0.9060`), and achieved `0.10333` RMSLE across the 584 normal market sales.

Look closely at Row 2 of the table, however: **standalone CatBoost beat the GA ensemble on raw dollar RMSE (`$22,937` vs `$23,700`) even while losing on RMSLE (`0.12912` vs `0.12819`).** That divergence illustrates metric geometry in practice: optimizing log-space error weights a 10% miss on a `$40,000` cottage identically to a 10% miss on a `$500,000` house, so `Regime-Gated Dual` traded slightly larger dollar residuals on sparse luxury outliers in exchange for tighter percentage accuracy across modest properties.

![Untouched test fit, error compression across every price decile D1 to D10, and dollar error distribution](./assets/hill_climb_diagnostics.png)

On the holdout diagnostic panels above, predictions hug the `y = x` diagonal cleanly up to `$500,000`, cutting baseline error spikes at both the distress bottom decile (`D1`) and the luxury top decile (`D10`).

Passing an internal holdout drawn from the same clean table confirmed the architecture worked in the lab. Real competitions, however, come with smaller official training splits, uncleaned test files, and distribution quirks that never show up in a textbook split.

---

## When the real competition disagrees with your experiments

Kaggle's live [House Prices competition](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) gives competitors only `1,460` official rows in `train.csv` and evaluates blind predictions on `1,459` rows in `test.csv`. Two caveats matter when reading any score on this public leaderboard: roughly 88 entries below `0.105` (down to `0.0000`) use public Ames dataset lookups rather than predictive models, placing legitimate Top 10% near `0.1195` and Top 5% near `0.1165`; furthermore, public LB scores are computed on a finite test subset rather than an infinite oracle.

My first submission (`v1`) followed conventional Kaggle advice by dropping the two famous `GrLivArea > 4000` partial-sale outliers from `train.csv` (leaving `1,458` rows) and stacking 16 diverse models with `BayesianRidge`. On local 10-fold CV, it scored a dazzling **`0.10478`**. On Kaggle's public leaderboard, it crashed to **`0.12439`** (Rank `#1,590`, bottom third of legitimate entries).

Why did `0.10478` local CV fail so badly on blind data? Inspecting `test.csv` feature distributions without ever touching test labels—a diagnostic suite I automated in [`oof_diagnostics.py`](https://github.com/ArkAung/skills/blob/main/skills/hill-climb-ml-model/scripts/oof_diagnostics.py)—exposed four compounding bugs inside 90 seconds:

1. **Silent scaler boundary pileups**: Imputing missing `GarageYrBlt` values with `0.0`, combined with an actual `GarageYrBlt = 2207` typo in `test.csv`, threw 78 test rows out onto the `±8.0` Yeo-Johnson clipping ceiling.
2. **Dropped rare test regimes**: `OneHotEncoder(min_frequency=3)` silently erased rare commercial-zone levels (`MSZoning = C (all)`, affecting 15 test homes), while global mode fills broke `MSSubClass` zoning and `"Typ"` `Functional` defaults.
3. **Outer-fold early-stopping leakage**: Passing `(X_va, y_va)` into base-model early stopping across tiny 146-row folds made Level-1 OOF predictions mildly optimistic relative to `test.csv`.
4. **Collinear variance inflation**: `BayesianRidge` assigned negative and amplified weights across those leaky, `r > 0.98` collinear inputs, pushing `std(test_pred)` above `std(y_train)`.

Fixing those four leaks on the `1,458`-row split in Submission 2 (`v2`: domain NA rules, `boxcox1p(0.15)` with safe `IQR > 1e-6` scaling, zero outer-validation early stopping, and non-negative convex GA) raised CV slightly from the leaky `0.10478` to an honest `0.10699`, while cutting public LB error sharply from `0.12439` to **`0.12121`** (`+695` places to `#895`).

### The extrapolation trap on `Id = 2550`

Auditing `test.csv` extremes uncovered a fifth failure that cleaning alone could not fix: `Id = 2550`, a `5,095`-square-foot partial sale in `Edwards`. Because `v2` deleted the two `GrLivArea > 4000` partial sales from `train.csv`, its linear and kernel models had never seen an oversized partial sale and extrapolated `Id = 2550` up to **`$953,000`**, whereas trees stayed bounded near `$575,000`. Restoring all `1,460` official training rows (`v3 All-1460`, `0.11669` honest CV) dropped LB error to `0.11959` (`#556`, inside the legitimate Top 10%), and blending that all-rows champion with `v2` (`v3 Portfolio`: `55%` All-1460 SLSQP + `30%` `v2` GA Regime-Gated + diverse GBDT/ResNet-PLR) reached **`0.11904`** (`#494`).

### Automated Residual Archaeology—and why Cycle 1 still slipped backward

Instead of guessing what All-1,460 still missed, I built [`self-evolving-ml-scientist`](https://github.com/ArkAung/skills/tree/main/skills/self-evolving-ml-scientist) to scan errors systematically via [`residual_archaeology.py`](https://github.com/ArkAung/skills/blob/main/skills/self-evolving-ml-scientist/scripts/residual_archaeology.py). Adversarial train-vs-test validation returned `ROC-AUC = 0.5116` (confirming almost no overall covariate shift), while error slicing pinpointed four blind spots on all 1,460 rows: the worst `1%` of houses drove **`30.1%` of total MSE**, homes lacking central air (`CentralAir = N`) carried `1.75x` average RMSE (`0.212` RMSLE), `SaleCondition = Abnorml` carried a `-0.0529` bias, and price deciles suffered classic shrinkage (`D1` `-0.0870`, `D10` `+0.0533`).

Cycle 1 (`v4`) responded via [`paradigm_spawner.py`](https://github.com/ArkAung/skills/blob/main/skills/self-evolving-ml-scientist/scripts/paradigm_spawner.py) by generating models across four orthogonal axes: predicting `log(SalePrice / EffectiveSF)` and multiplying footprint back out (cutting target standard deviation by `42%` and curing tree upper-tail ceilings), fitting B-splines with smooth Cauchy-IRLS sample weights to downweight extreme residuals without deleting rows, training ordered CatBoost (`max_ctr_complexity=2`) with targeted quality/age/AC interactions, and adding a Tukey trimean quantile LightGBM (`0.25*Q25 + 0.50*Q50 + 0.25*Q75`) plus bidirectional hybrids.

Combined in [`meta_coevolution.py`](https://github.com/ArkAung/skills/blob/main/skills/self-evolving-ml-scientist/scripts/meta_coevolution.py), honest All-1,460 10-fold CV fell dramatically from `0.11669` down to **`0.11198`**—yet live Kaggle error **worsened** to **`0.11923`** (`#516`), slipping 22 spots behind `v3 Portfolio`. Calibration diagnostics logged by [`meta_memory.py`](https://github.com/ArkAung/skills/blob/main/skills/self-evolving-ml-scientist/scripts/meta_memory.py) showed why: fold-cleaned linear splines in the pool were still extrapolating past **`$1,033,943`** on out-of-range test rows.

### Taming unbounded tails (`v5`, `v6`) and pruning Cycle 4 (`v8a`)

Cycle 2 (`v5`) solved that extrapolation failure directly without giving up linear slope accuracy. Wrapping unbounded clean-slope linear and ResNet-PLR predictions in a smooth `tanh` guardrail anchored around the All-1,460 oblivious-tree median left interior predictions intact while capping extreme test deviations:

```python
def soft_tail_guard(pred_unbounded: np.ndarray, pred_anchor: np.ndarray, max_dev: float = 0.25) -> np.ndarray:
  diff = np.asarray(pred_unbounded, dtype=float) - np.asarray(pred_anchor, dtype=float)
  scale = max(float(max_dev), 1e-6)
  return np.asarray(pred_anchor, dtype=float) + scale * np.tanh(diff / scale)
```

With `max_dev` tuned strictly inside each outer training fold (`0.16`), `soft_tail_guard` cut the fold-cleaned spline model's honest All-1,460 10-fold error from `0.1276` to `0.11155` in zero extra training time. Adding tail-guarded ResNet-PLR, fold-wise MLE Box-Cox, and seed-bagged CatBoost pushed Cycle 2 (`v5`) to `0.11086` CV and broke below `0.1190` on Kaggle (`0.11895`, `#483`). Cycle 3 (`v6`) then decoupled tail-guarded Lasso, ElasticNet, RBF SVR, and KernelRidge independently and crossed `Price / EffectiveSF` ratio targets with tail-guarded splines (`PPSF_FoldClean_Guard_SplineLassoSVR`, `0.11056` solo CV!), lifting Caruana greedy / regularized SLSQP to `0.10977` honest CV with zero `oof_diagnostics.py` warnings (automatically rejecting piecewise tail stretching when it improved only 7 of 10 folds) and **`0.11884` LB** (`#471`).

A post-submission Cycle 4 study (`v8a`) pushed error analysis even deeper into rare regimes—uncovering systematic underprediction on commercial zoning (`MSZoning = C (all)`, `-0.1206` across 10 train and 15 test rows), defective `Functional = Maj2` (`-0.0960`), `OverallCond = 3` (`-0.0586`), and railway proximity (`Condition1 = RRAe`, `-0.0613`)—and observed that naive `Price / EffectiveSF` assumes unit living-area elasticity (`1.0`) when the true partial elasticity after controlling for quality, condition, and age is `0.5819`. Cycle 4 tested three new primitives in `paradigm_spawner.py` with low-smoothing (`smoothing = 2.5`) rare-regime encoding: a clipped structural Huber hedonic index (`HedonicIndexDecomposer`, compressing residual std from `0.3993` to `0.1372`), exact Cholesky Gaussian Process regression (`fit_predict_gpr_oof` with Matérn 3/2 + dot-product kernels), and an 18-neighbor comparable-sales adjuster (`LocalCompAppraiser`). Dumping every Cycle 4 run unpruned into a 24-model arena **degraded** ensemble CV from `0.1098` to `0.1102` because axis-aligned GBDTs struggled on dense hedonic residuals (`0.1158` vs `0.1129` for direct CatBoost). Running marginal nested-CV pruning fixed that mistake: dropping the comparable-sales adjuster and hedonic trees while keeping Cholesky GPR (`0.1151` solo, `11.3%` weight) and the updated ratio spline (`0.1114` solo, `14.8%` weight) set a new All-1,460 honest CV low of **`0.1097`**.

![Residual archaeology diagnostic pockets and 4-axis paradigm CV progression across cycles](./assets/residual_archaeology_and_paradigms.png)

Before making Submission 8, comparing `test.csv` predictions between the All-1,460 Cycle 3 champion (`v6`) and the multi-regime portfolio (`v3_portfolio`) revealed a `0.0270` log RMSD disagreement concentrated on anomalous partial sales such as `Id = 2550` (`$274,908` from `v6` vs `$462,239` from `v3_portfolio`). Bridging them at `0.68 * v6 + 0.32 * v3_portfolio` (`v7`, `pred_log_std = 0.3953` vs `y_train_std = 0.3994`) hedged that tail ambiguity and lowered live Kaggle error to **`0.11823`** (**Rank `#409`** overall, `#321` of `4,548` legitimate entries, **Top `7.1%`**):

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

![Step-by-step replay of all eight live Kaggle submissions from leaky stacker to cross-pipeline ensemble](./assets/anim_kaggle_evolution.gif)

Plotting the eight submissions side by side makes the turning point unmistakable: the first 695 ranks came from repairing silent data bugs and validation leaks (`v1 -> v2`), while target decomposition, smooth `tanh` tail-guarding, and cross-pipeline hedging earned the remaining 486 places inside the top decile.

---

## What did the experiments actually teach us?

Looking back across both the 2,930-home Ames split and Kaggle's blind test file, four practical lessons stand out—and they apply well beyond house prices:

1. **Local CV, an untouched holdout, and a live leaderboard fail in completely different ways.** Local CV (`0.10478` vs `0.10699`) missed outer-fold early-stopping leakage and collinear meta-variance; the internal holdout (`+0.018` shift) tested rare distress outliers inside the same clean schema; and Kaggle's unseen `test.csv` punished zero-filled `GarageYrBlt` typos, dropped rare `MSZoning` categories, and out-of-range spline extrapolation on `Id = 2550`.
2. **Data hygiene and extrapolation control beat architectural novelty on small datasets.** Even with six genetic combination formulas, Fourier embeddings, Gaussian processes, and 130,500 slice comparisons in the loop, fixing `GarageYrBlt = 2207`, stopping outer-fold early-stopping leakage, bounding prediction variance (`std(test_pred) <= std(y_train)`), and capping linear tails with `soft_tail_guard` drove far more real-world leaderboard progress (`0.12439 -> 0.11823`, `+1,181` places) than any single neural or GBDT architecture change.
3. **Sophisticated ideas must prove marginal lift—and earn pruning when they don't.** Cycle 1's `0.11198` CV degraded live LB because unguarded splines exploded; Cycle 4's hedonic trees and comparable-sales adjuster hurt ensemble CV when dumped unpruned into the pool. Automated hypotheses only become reliable when paired with strict nested-CV pruning and pre-submission distribution audits.
4. **Diversity and regime conditioning matter most once measurements are honest.** Once leaks and tail blowups were controlled, combining genuinely distinct inductive biases—oblivious trees, smooth splines, RBF kernels, Gaussian processes, and Fourier neural networks—and letting the ensemble adapt across price regimes (`$105,200` cutoff) delivered consistent gains across CV, unseen holdout, and live competition slices alike.

---

### Code and reproducibility

Install the reusable skills plugin with `agy plugin install https://github.com/ArkAung/skills.git` or browse [`github.com/ArkAung/skills`](https://github.com/ArkAung/skills):

- `hill-climb-ml-model`: [`cv_and_ledger.py`](https://github.com/ArkAung/skills/blob/main/skills/hill-climb-ml-model/scripts/cv_and_ledger.py), [`tabular_resnet_plr.py`](https://github.com/ArkAung/skills/blob/main/skills/hill-climb-ml-model/scripts/tabular_resnet_plr.py), [`ensemble_climb.py`](https://github.com/ArkAung/skills/blob/main/skills/hill-climb-ml-model/scripts/ensemble_climb.py), [`genetic_breed.py`](https://github.com/ArkAung/skills/blob/main/skills/hill-climb-ml-model/scripts/genetic_breed.py), [`elo_arena.py`](https://github.com/ArkAung/skills/blob/main/skills/hill-climb-ml-model/scripts/elo_arena.py), and [`oof_diagnostics.py`](https://github.com/ArkAung/skills/blob/main/skills/hill-climb-ml-model/scripts/oof_diagnostics.py).
- `self-evolving-ml-scientist`: [`residual_archaeology.py`](https://github.com/ArkAung/skills/blob/main/skills/self-evolving-ml-scientist/scripts/residual_archaeology.py), [`paradigm_spawner.py`](https://github.com/ArkAung/skills/blob/main/skills/self-evolving-ml-scientist/scripts/paradigm_spawner.py), [`meta_coevolution.py`](https://github.com/ArkAung/skills/blob/main/skills/self-evolving-ml-scientist/scripts/meta_coevolution.py), and [`meta_memory.py`](https://github.com/ArkAung/skills/blob/main/skills/self-evolving-ml-scientist/scripts/meta_memory.py).
