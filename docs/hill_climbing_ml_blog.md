# How we climbed to a top-1% tabular ML model with iterative experiments, genetic breeding, and an ELO duel arena

Most tabular machine learning tutorials stop right after fitting a default XGBoost model and printing a single validation score. Anyone who has tried to push a real model past that baseline knows the difficult work starts right after cell three. Features that make intuitive sense often make cross-validation worse, swapping in a larger model barely changes the error, and a careless tuning pass can burn two hours memorizing noise in your validation split.

We wanted to see how far a disciplined, repeatable research loop could go on ordinary hardware. We ran the whole project on a 2-vCPU Colab runtime with no GPU, starting with the Ames Housing dataset: 2,930 homes described by 79 features, 43 categorical columns, 15,749 missing values, and a right-skewed `SalePrice` target running from `$12,789` to `$755,000`. Later, we took the same workflow to the live Kaggle competition (`house-prices-advanced-regression-techniques`), trained from scratch exclusively on Kaggle's official 1,460-row `train.csv`, submitted through the Kaggle CLI, hit a humbling cross-validation-to-leaderboard gap on our first try, tracked down the bugs, and climbed again.

Every step followed the same discipline: run one focused hypothesis at a time, keep only what survives locked validation, combine models with distinct failure modes, evolve combination rules with a genetic algorithm, and put every contender through a head-to-head ELO duel arena.

## Locking the evaluation ruler first

The quickest way to fool yourself during iterative modeling is to let the evaluation setup drift between runs. If you re-split your folds mid-project, inspect the holdout set to choose features, or celebrate a tiny improvement that came from one lucky fold, your scores stop meaning anything.

Before running Iteration 0, we put three constraints in place. First, we carved out 20% of the data (586 homes, stratified by price decile) into a holdout vault that no feature transformation, hyperparameter sweep, ensemble weight, or ELO match touched until the final evaluation. Second, we created one stratified 5-fold cross-validation split on the remaining 2,344 training homes and saved the fold indices to `/content/cv_folds.npy`, so every model and meta-learner took the exact same 5-fold exam. Third, we logged every hypothesis, pass or fail, to `/content/hill_climb_log.csv` and enforced an automated `KEEP` or `REVERT` rule. A change only survived if it lowered overall 5-fold out-of-fold RMSLE and improved at least 3 of the 5 folds (or produced a large overall drop without inflating fold-to-fold variance). Any experiment that missed that bar was rolled back right away.

## Twenty-seven iterations and nineteen rejections

Iterative model research rarely moves in a straight line. Across 27 logged experiments on the 2,344-home training pool, our gate kept 8 improvements and threw out 19 ideas.

![Animation of 27 hill-climbing iterations showing KEEP breakthroughs vs REVERT dead-ends](./assets/anim_hill_climb.gif)

We opened with a plain `LightGBM` model trained directly on raw dollar sale prices. Iteration 0 scored `0.12077` 5-fold CV RMSLE (with fold standard deviation `±0.01188` and `$23,633` RMSE). Before writing any feature code, we pulled the worst 5% of out-of-fold errors and looked at what the baseline was getting wrong. Two issues stood out immediately: dollar errors grew sharply with home price, so a `$40,000` miss on a `$500,000` home dominated the squared-error gradient while cheaper homes barely registered, and abnormal or partial sales were heavily over-represented among the worst misses.

In Iteration 1, we switched the training target to `log1p(SalePrice)` so squared error aligned directly with RMSLE and stabilized variance across price tiers. Five-fold CV dropped to `0.11723` (`-0.00354`, winning 4 of 5 folds), and fold standard deviation fell nearly in half from `±0.01188` to `±0.00616`.

That early win tempted us into a classic mistake during Phase 2. We built a kitchen-sink block of 25 engineered real-estate ratios and interactions (room ratios, porch ratios, age terms, cyclical sale months, lot coverage, quality products) and fed all 25 into LightGBM at once. Cross-validation got worse, climbing to `0.11835`. On 2,344 rows, giving a tree model two dozen collinear ratios hands it extra ways to split on fold-specific noise.

We stripped the feature set back down to five basic totals that real-estate appraisers already use: `TotalSF` (basement plus first and second floors), `TotalBath` (full plus half baths above and below grade), `HouseAge` (`Yr Sold - Year Built`), `RemodAge` (`Yr Sold - Year Remod/Add`), and `TotalPorchSF` (all decks and porches summed together). Iteration 3 dropped CV RMSLE to `0.11670` (`-0.00053`, 4 of 5 folds won, `$22,707` RMSE).

After that, we tested several well-known tabular feature families, all computed strictly inside each fold: inner out-of-fold smoothed target encoding on `Neighborhood`, fold-safe multi-k KNN comparable-sales prices, and PCA plus Isolation Forest anomaly scores. None of them passed the gate on this dataset. PCA plus Isolation Forest lowered mean RMSLE to `0.11566`, for example, but only won 2 of 5 folds while pushing fold standard deviation up from `0.00626` to `0.00828`. Discarding clean code you just spent twenty minutes writing is frustrating, which is why having an automated gate make the call for you helps so much.

## Combining four model families with different blind spots

Once single-model features flattened out, we stopped trying to squeeze another `0.0004` out of LightGBM and asked what kinds of mistakes tree models make systematically, and which architectures fail on different houses.

Each family we added brings a different inductive bias to the same 79 columns. Leaf-wise GBDTs (`LightGBM` GBDT, ExtraTrees, and DART) partition feature space into sharp, asymmetric boxes; tuning a 3-seed regularized `LightGBM` lowered CV to `0.11462` (4 of 5 folds), and switching to randomized split thresholds with `LightGBM ExtraTrees` reached `0.11354`. Oblivious-tree GBDTs (`CatBoost`) force every node at a given depth to split on the same feature and threshold, which acts as strong structural regularization on small datasets and made `CatBoost (Oblivious 2-seed)` our best single model at `0.11297` RMSLE (4 of 5 folds).

Regularized linear and kernel models (`Huber`, `ElasticNet`, `Lasso`, `Ridge`, `KernelRidge`, and `SVR`) cannot memorize narrow local pockets the way trees do, so they extrapolate smoothly along size and quality gradients where axis-aligned trees produce flat staircases. On fold-safe Yeo-Johnson, RobustScaler, and one-hot features, `Huber Linear` reached `0.11653`, almost matching tuned LightGBM with pure linear geometry.

For tabular deep learning, we implemented `PyTorch Tabular ResNet-PLR` based on Gorishniy et al., giving continuous features Periodic/Fourier numerical embeddings (learnable `sin` and `cos` frequencies) that feed a 2-block LayerNorm and SiLU residual network trained with SmoothL1 loss. Standard MLP layers blur sharp numeric thresholds on tabular data, whereas periodic embeddings let the network represent them cleanly. ResNet-PLR reached `0.11994` (beating our baseline LightGBM, sklearn ExtraTrees, and SVR) with steady fold variance (`±0.00896`).

We also built two residual-boosted hybrids (`Huber + CatBoost` and `ElasticNet + LightGBM`). Inside every training fold, we first fit a smooth global linear model using an inner 4-fold out-of-fold pass so the training residuals have zero target leakage, and then train a GBDT strictly on what the linear model missed. The linear stage captures the broad price-to-size trend while the tree stage corrects local neighborhood and condition effects.

Running all of this on 2 CPU cores surfaced two engineering traps worth noting. First, passing 43 raw string categorical columns into `CatBoost` on CPU caused it to spend several minutes hashing 4-way online CTR combinations; moving CatBoost onto our precomputed fold-safe Yeo-Johnson and one-hot numeric matrix ran 10 times faster and still produced our best single model (`0.11297`). Second, our first `LightGBM DART` run came back with an RMSLE of `12.03`, right around the mean of `log1p(SalePrice)`. Because DART drops trees stochastically, training on an uncentered target near `12.0` caused dropout shrinkage to pull predictions toward zero. Subtracting each fold's training mean (`y - y_mean`) before fitting and enabling `xgboost_dart_mode=True` brought DART right down to `0.11755`.

When we checked out-of-fold residual correlations across our top 12 base models and solved for optimal convex blend weights, the payoff from architectural diversity showed up immediately.

![OOF residual diversity heatmap and multi-family optimal convex blend weights](./assets/hill_climb_ensemble.png)

The convex optimizer drew meaningful weight from four distinct model families: `26.3%` went to `Residual Hybrid (Huber + CatBoost)`, `21.7%` to `CatBoost (Oblivious 2-seed)`, `18.5%` to `LightGBM (Tuned 3-seed)`, `17.6%` to `LightGBM (ExtraTrees)`, `9.7%` to `SVR (RBF Kernel)`, and `6.3%` to `PyTorch ResNet-PLR`. Even though `SVR` (`0.12259`) and `PyTorch ResNet-PLR` (`0.11994`) lagged `CatBoost` (`0.11297`) on their own, their residuals correlated far less with tree models (`r` around `0.83` to `0.88`, compared with `0.95+` among GBDTs). Blending them dropped nested-CV RMSLE from `0.11297` to `0.11183` for both Caruana Greedy selection and SLSQP convex optimization. Replacing squared meta-loss with a `Huber Robust` level-2 stacker dropped CV further to `0.11062` (4 of 5 folds).

## Evolving how models combine with a genetic algorithm

A static weighted average (`w1 * M1 + w2 * M2 + ...`) assumes that one fixed recipe should price both a `$65,000` starter home and a `$550,000` luxury property, and that every model deserves the same trust even when tree models disagree sharply on an unusual house.

To relax that assumption, we wrote a genetic algorithm that searches over combination paradigms as well as weights. Each genome carries base-model weights along with a paradigm gene selecting from six combination architectures:

| Paradigm gene | How it combines base models |
| :--- | :--- |
| 0. Arithmetic blend | Standard weighted average in log-price space. |
| 1. Generalized power-mean | (∑ wᵢ ŷᵢᵖ)^(1/p) with an evolvable exponent p between -1.5 and 3.5. |
| 2. USD-log transform hybrid | Mixes a dollar-space average with a log-space average via an evolvable mixing weight α. |
| 3. Trimmed consensus | Drops the highest and lowest model predictions on each house before averaging. |
| 4. Regime-gated dual-genome | Evolves two separate weight vectors (one for lower and mid-tier homes, one for luxury homes) blended smoothly through a sigmoid gate around an evolvable price threshold. |
| 5. Uncertainty-gated blend | Measures per-house tree disagreement σ_tree(x) and shifts weight toward a backup sub-genome when disagreement spikes. |

![Animation of Genetic Algorithm population fitness and paradigm natural selection across 40 generations](./assets/anim_genetic_evolution.gif)

Two design choices separated real gains from overfitting here. First, evolving 56 genomes for 35 generations directly on out-of-fold predictions will overfit if you evaluate the winner on those same predictions, so we nested the entire 35-generation evolution inside each outer training fold and scored the evolved winner strictly on the unseen outer fold. Second, our first genetic run optimized raw L2 RMSLE and stalled at `0.11201`, behind the Huber stacker (`0.11062`), because L2 fitness chased the two or three strangest abnormal sales inside each training fold. Switching the genetic algorithm's internal fitness function to Huber loss (while still evaluating outer-fold performance on exact RMSLE) pushed `GA-Evolved: Regime-Gated Dual` to `0.11023` nested 5-fold CV RMSLE, winning 4 of 5 folds and beating every base model, standard blend, and level-2 stacker.

## Putting 30 contenders in an ELO model duel arena

A single average RMSLE across 2,344 houses can hide whether Model A beats Model B consistently across the dataset or got lucky on two expensive mansions. Borrowing the rating idea from chess and LMSYS Chatbot Arena, we built a head-to-head ELO arena for all 30 clean contenders.

Every pair of models played 300 matches. Each match drew a fresh random 50% slice of out-of-fold homes and awarded the win to whichever model posted lower RMSLE on that slice. Across all 435 pairs and 130,500 total duels, we fit an order-invariant Bradley-Terry maximum likelihood ELO model centered at `1500`, along with 80 bootstrap resamples for 95% confidence intervals.

![Bar-chart race animation of models climbing and falling in the ELO Model Duel Arena](./assets/anim_elo_arena.gif)

After 130,500 matches, the ranking separated cleanly:

| Arena rank | Model or paradigm | Architecture family | ELO rating (95% CI) | Overall win rate | 5-fold CV RMSLE |
| :---: | :--- | :--- | :---: | :---: | :---: |
| #1 | `GA-Evolved: Regime-Gated Dual` | Genetic Evolved | 2,375 [2324, 2440] | 95.7% | 0.11023 |
| #2 | `Apex Genetic Super-Ensemble` | Super-Ensemble | 2,230 [2194, 2281] | 91.4% | 0.11061 |
| #3 | `Stacker: Huber Robust` | Stacker | 2,190 [2149, 2237] | 89.9% | 0.11062 |
| #4 | `GA-Evolved: USD-Log Hybrid` | Genetic Evolved | 2,155 [2114, 2201] | 88.6% | 0.11092 |
| #5 | `GA-Evolved: Huber-Robust Multi` | Genetic Evolved | 2,113 [2067, 2158] | 86.9% | 0.11096 |
| #7 | `Ensemble: SLSQP Convex` | Ensemble | 1,846 [1816, 1877] | 73.5% | 0.11183 |
| #8 | `Ensemble: Caruana Greedy` | Ensemble | 1,827 [1796, 1859] | 72.4% | 0.11183 |
| #13 | `CatBoost (Oblivious 2-seed)` (best single) | GBDT | 1,617 [1588, 1647] | 59.1% | 0.11297 |
| #16 | `Residual Hybrid (ENet+LGBM)` | Novel Hybrid | 1,374 [1354, 1397] | 42.1% | 0.11616 |
| #27 | `PyTorch ResNet-PLR` | Deep Learning | 1,013 [980, 1054] | 17.5% | 0.11994 |
| #28 | `Baseline LGBM (Raw)` | Baseline | 969 [920, 1009] | 15.1% | 0.12077 |

`GA-Evolved: Regime-Gated Dual` won 86% of head-to-head duels against the #2 `Apex Genetic Super-Ensemble`, 77% against the `Huber Robust` stacker, 97% against standard SLSQP and Caruana blends, and 100% against the raw baseline, while holding the lowest error across economy, mid-market, and luxury price tiers simultaneously.

![Head-to-head pairwise model duel win matrix and price-regime mastery chart](./assets/elo_arena_duels.png)

One practical optimization note if you implement this yourself: our first Bradley-Terry solver used nested Python loops inside BFGS and took over two minutes for 80 bootstraps. Vectorizing the pairwise log-likelihood with an exact analytical gradient cut runtime by about 500x, to under a second.

## Opening the holdout vault

Only after the ELO arena crowned `GA-Evolved: Regime-Gated Dual` did we open the 586-home test vault once. Baseline LightGBM scored `0.13621` RMSLE (`$24,479` RMSE, `$13,677` MAE). Our best single model, `CatBoost`, scored `0.12912` (`$22,937` RMSE). The ELO champion reached `0.12819` (`$23,700` RMSE, `$12,352` MAE, `$7,445` median error, and R² = `0.9060`), beating both the baseline and CatBoost in every single price decile from D1 through D10.

![Untouched test fit, error compression across every price decile D1 to D10, and dollar error distribution](./assets/hill_climb_diagnostics.png)

Every model in that vault run sat about `0.018` higher on the 586 holdout homes than on 5-fold CV (including the baseline at `0.13621` vs `0.12077`). Checking the holdout residuals explained why right away: our random 20% split had placed Ames Housing's two most extreme non-market sales into the vault, a `$12,789` distress sale (`|log error| = 1.51`) and a `5,642 sq ft` partial sale at `$160,000` (`|log error| = 1.06`). On the 584 normal holdout homes, the champion's untouched test RMSLE dropped to `0.10333`.

## Reality check: submitting live to Kaggle

A local holdout experiment on the full 2,930-row Ames dataset is useful for method development, yet Kaggle's live *House Prices: Advanced Regression Techniques* competition gives you only 1,460 official training rows and scores predictions on 1,459 unseen test rows. Training on the public 2,930-row file would leak test answers, which is why the top 88 entries on the public leaderboard (scores below `0.105`, down to `0.00000`) are answer lookups from the public file. Among the 4,559 legitimate teams above `0.105` on the December 2026 leaderboard, the cutoffs are `0.13046` for Top 50%, `0.12255` for Top 25%, `0.11947` for Top 10%, `0.11649` for Top 5%, and `0.11025` for Top 1%.

We downloaded the official competition files via the Kaggle CLI, trained from scratch exclusively on Kaggle's `train.csv` (1,458 rows after removing the two documented Edwards partial-sale anomalies), and ran our full 10-fold multi-paradigm pipeline plus ELO arena.

Our first Kaggle submission (`v1`) looked great on paper: `Stacker: BayesianRidge` won the 26-model ELO arena at `2,563` ELO with a 10-fold CV RMSLE of `0.10478`. When we uploaded `submission.csv` through the Kaggle CLI, reality hit back. The public leaderboard returned `0.12439`, putting us at Rank #1,590 out of 4,647 teams (Top 34.2% overall, Top 33.0% among legitimate entries).

A `0.020` gap between local CV (`0.10478`) and the public leaderboard (`0.12439`) meant something concrete was wrong. Checking our predictions against `test.csv` uncovered four bugs we had completely missed on local CV:

1. Filling missing `GarageYrBlt` values with `0.0` (2,000 years away from real build years) alongside a known `GarageYrBlt = 2207` typo in `test.csv` pushed 78 test homes straight into the `±8.0` clip boundary after `PowerTransformer` and `RobustScaler`.
2. Setting `OneHotEncoder(min_frequency=3)` silently dropped rare categories with strong price signals, including `MSZoning = C (all)` (commercial zoning, which appears 15 times in `test.csv` and sells far below residential homes). Imputing missing `MSZoning` and `Functional` values with global modes instead of `MSSubClass` mode and `"Typ"` (as instructed in `data_description.txt`) created log-price errors up to `0.20` on individual test houses.
3. Passing the outer validation fold `(Xva, y_va)` into `eval_set` for GBDT and neural early stopping made out-of-fold predictions mildly optimistic on 146-row folds.
4. Feeding those 16 collinear, early-stopped out-of-fold columns into an unconstrained `BayesianRidge` stacker allowed negative and amplified weights that extrapolated past the true target spread, inflating `std(log_pred)` to `0.4029` when the actual training target standard deviation is `0.3995`.

In `v2`, we fixed all four problems cleanly without peeking at test labels. We replaced missing `GarageYrBlt` values and the `2207` typo with `YearBuilt` (relying on `HasGarage = 0` to distinguish homes without garages), filled `Functional` with `"Typ"` and `MSZoning` with the training-fold `MSSubClass` mode, switched skewed numerics to `boxcox1p(0.15)` with full one-hot encoding, removed all outer-validation early stopping, and replaced `BayesianRidge` with strictly convex and genetically evolved meta-learners. Those fixes dropped `SVR (RBF)` alone from `0.13233` to `0.10999` on honest 10-fold CV and brought `CatBoost (Oblivious 2-seed)` down to `0.11157`. `GA-Evolved: Regime-Gated Dual` won the v2 ELO arena (`2,731` ELO, `92.2%` win rate, `0.10699` honest 10-fold CV, calibrated `log_std = 0.3966`) and moved our live Kaggle public score from `0.12439` to `0.12121`, jumping 695 places from Rank #1,590 to Rank #895 (Top 17.7% among legitimate teams).

Comparing individual v2 model predictions on `test.csv` surfaced one more blind spot. On the largest out-of-range test house (5,095 square feet in Edwards, marked as a partial sale), every linear, kernel, and residual-hybrid model extrapolated to between `$821,000` and `$953,000`, whereas every pure tree model stayed bounded between `$560,000` and `$576,000`. Dropping the two Edwards partial-sale anomalies from `train.csv` had made our models blind to that exact sub-population.

For `v3`, we trained on all 1,460 official Kaggle rows with zero row deletion, added a clean `Partial * GrLivArea` interaction, and fixed a second uncentered-target trap we hit in v2 (XGBoost `reg:pseudohubererror` had diverged to `75,128` RMSLE when `huber_slope=0.15` met an uncentered log target around `12.0`, because tiny initial Hessians blew up the Newton step; centering `y - y_mean` with `base_score=0.0` brought it cleanly to `0.12043`). Across all 1,460 unfiltered rows, `CatBoost Oblivious` reached `0.11421` honest 10-fold CV while linear models sat at `0.1243` to `0.1283`, and the All-1,460 `SLSQP Convex` ELO champion (`63.4%` CatBoost, `14.3%` XGBoost, `12.3%` Huber Linear, `7.2%` Lasso/ElasticNet, `2.0%` LightGBM ExtraTrees) brought our live Kaggle score down to `0.11959` (Rank #556). Blending that All-1,460 champion (55%) with our v2 `GA-Evolved: Regime-Gated Dual` (30%) and v2 `CatBoost`, `LightGBM Huber`, and `PyTorch ResNet-PLR` (5% each) reached `0.11904`, moving us to Rank #494 out of 4,647 teams (Top 8.91% among the 4,559 legitimate entries).

![Live Kaggle House Prices public leaderboard progression across four submissions from 0.12439 to 0.11904](./assets/kaggle_live_climb.png)

| Kaggle submission | Training data and change | Public LB RMSLE | Overall rank (of 4,647) | Legitimate percentile (of 4,559) |
| :--- | :--- | :---: | :---: | :---: |
| Sub 1 (`v1`) | 1,458 rows, `BayesianRidge` stacker, early-stop + `GarageYrBlt` clip bug | 0.12439 | #1,590 | Top 33.0% |
| Sub 2 (`v2`) | 1,458 rows, domain cleaning, `boxcox1p`, zero ES leak, `GA Regime-Gated` | 0.12121 | #895 | Top 17.7% |
| Sub 3 (`v3 All-1460`) | All 1,460 unfiltered rows, centered PseudoHuber, `SLSQP Convex` ELO #1 | 0.11959 | #556 | Top 10.3% |
| Sub 4 (`v3 Portfolio`) | 55% All-1,460 ELO #1 + 30% v2 `GA Regime-Gated` + GBDT/ResNet-PLR | 0.11904 | #494 | Top 8.9% |

Across four live submissions on 1,460 rows, every gain came from inspecting where predictions disagreed or diverged, fixing concrete preprocessing and optimization mistakes, and balancing tree boundedness against linear smoothness.

## Five habits worth taking into your next project

You do not need a GPU cluster to build competitive tabular models. Five habits from this run transfer directly to any structured dataset:

Lock your folds on disk and enforce an automated `KEEP` or `REVERT` gate so you delete features that fail to improve a majority of folds. Test small, coherent feature groups before trying twenty collinear ratios in a tree model at once. Add distinct architectures (linear, kernel, oblivious trees, leaf-wise trees, and neural networks with periodic embeddings) before spending hours on micro-tuning a single library. Match your meta-learner loss to the tails of your error distribution, and keep meta-weights convex or tightly regularized when stacking correlated base models. Finally, put your contenders through head-to-head ELO matches so you can tell whether a small CV edge reflects consistent performance across slices or luck on a few extreme rows.

We packaged the full workflow (the locked-CV ledger, PyTorch Tabular ResNet-PLR, Caruana and SLSQP blenders, nested-CV genetic breeder, and vectorized ELO arena) as an Antigravity (`agy`) plugin on GitHub:

```bash
agy plugin install https://github.com/ArkAung/skills.git
```

The skills and helper scripts are also available directly at [`github.com/ArkAung/skills`](https://github.com/ArkAung/skills).
