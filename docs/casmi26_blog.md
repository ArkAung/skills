# Enveda CASMI 2026: Identifying Unknown Natural Products from Tandem Mass Spectra

After eight cycles of automated ML research on Ames Housing, I am applying the same zero-leakage experimental discipline and multi-backend compute engine to [Enveda CASMI 2026](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra): predicting 2D molecular structures from LC-MS/MS tandem mass spectra across a 6,935-team field before the December 14, 2026 deadline.

Mass spectrometry sets a much sharper trap than continuous tabular regression. On House Prices, nudging a log prediction closer to ground truth lowers RMSLE everywhere. CASMI 2026 scores Mean Reciprocal Rank at 25 (`MRR@25`) on exact topological graph identity, so a prediction that misses by a single hydroxyl shift scores zero. Worse yet, naive cross-validation on `train.parquet` moves in the opposite direction of public leaderboard gains.

You can follow active compute workers, 3-tier validation benchmarks, candidate recall audits, Bradley-Terry ELO duels, and live Kaggle Code Competition submissions inside [CASMI 2026 Live](#casmi26-live).

## What the competition actually scores

An LC-MS/MS mass spectrometer ionizes each molecule into charged adducts such as `[M+H]+`, `[M+NH4]+`, or `[M-H]-`, weighs the intact precursor ion to sub-10 ppm precision, and fragments that isolated ion inside a collision cell across one or more collision energies (eV). Each scan stores an array of fragment mass-to-charge (`m/z`) values paired with base-peak-normalized intensities.

In the test set, a single `molecule_id` comes with roughly one to sixteen Bruker `timsTOF` spectra acquired across different adducts or collision energies. Rather than emitting guesses per scan, I have to pool evidence across all spectra belonging to a molecule and rank up to 25 candidate SMILES strings best-first, joined by semicolons.

Scoring follows three strict rules verified against the competition specification and evaluation notebook:

1. **Exact 2D connectivity only**: Both predicted and ground-truth SMILES are standardized via RDKit's `TautomerEnumerator().Canonicalize()` (pinned to `rdkit==2026.3.3`) and truncated to the first 14 characters of their InChIKey (`InChIKey14`). Stereocenters and tautomer proton shifts are forgiven, while any connectivity error scores zero.
2. **Reciprocal rank reward (`MRR@25`)**: Finding the right key at position 1 scores `1.0`, position 2 scores `0.5`, position 25 scores `0.04`, and missing all 25 slots scores `0.0`.
3. **Zero NIST contamination and offline code execution**: Submissions run inside Kaggle Code Notebooks with internet disabled (`<= 9` hours). Host guidance forbids any training set, spectral index, or checkpoint trained on commercial NIST libraries (such as NIST17/20/23). Every model in my pipeline must come purely from `train.parquet` or verified open resources: [Enveda-180](https://chemrxiv.org/doi/10.26434/chemrxiv.15004319), [MassSpecGym](https://huggingface.co/datasets/roman-bushuiev/MassSpecGym), MassSpecGym-trained [GLACIER / ICEBERG](https://github.com/coleygroup/ms-pred), [DreaMS](https://github.com/pluskal-lab/DreaMS), COCONUT 2.0, PubChemLite, GNPS, MassBank, and MoNA.

## Why naive validation lies on CASMI 2026

On Kaggle House Prices, adversarial validation confirmed that train and test covariates shared nearly identical geometry (`adv_auc = 0.511`). Here, the hidden test set mixes three distinct chemical regimes in undisclosed proportions:

- **Tier A (Library-Known Structures)**: Molecules whose 2D skeleton already appears in public reference spectra (`train.parquet`, GNPS, MassBank, MoNA), solvable with multi-spectrum cosine, neutral-loss, and [Spectral Entropy similarity](https://www.nature.com/articles/s41592-021-01331-z).
- **Tier B (Zero-Spectra Open-Catalog Structures)**: Compounds missing from public spectral libraries whose 2D structures exist in open chemical catalogs such as COCONUT 2.0 or PubChemLite. Identifying these depends on accurate neutral-mass inference across adducts, molecular formula plausibility, spectrum-to-fingerprint neural predictors, analog Tanimoto propagation, and forward MS/MS simulators like [GLACIER](https://arxiv.org/abs/2606.29161v1).
- **Tier C (Novel Unknowns)**: Uncatalogued natural products or analogs outside PubChemLite and COCONUT, reachable only via analog-mutation de novo editing or generative models.

Two traps distort naive cross-validation immediately. First, the precomputed `inchikey14` column shipped in `train.parquet` disagrees with the pinned RDKit `2026.3.3` tautomer-canonical `metric_key` on `4,459` of `277,566` unique structures (`1.61%`). I compute `metric_key` once from canonical SMILES and use it everywhere for deduplication, folding, and evaluation. Second, every molecule present in `train.parquet` has public spectra by construction, which correlates strongly with appearing in natural-product catalogs. Learning-to-rank models fed catalog popularity flags climb locally while stalling or regressing on zero-spectra test queries. Breaking tied constant features in row order introduces a related leak by passing initial pool sort order through ordinal rank columns, so I replace ordinal ranks with shared average ranks (`method="average"`).

## What the full dataset audit revealed

Running full-table `rdkit==2026.03.3` standardization and sub-50 ppm adduct reconciliation across `2,539,608` spectra on Colab L4 surfaced three immediate wins for retrieval quality:

![CASMI 2026 Data Audit: Library Sources and Adduct Distribution](./assets/casmi26_eda_spectra_landscape.png)

- **Key canonicalization (`274,198` clean 2D keys)**: All `277,566` unique SMILES parsed without failures (`0` invalid rows), collapsing tautomers and duplicate annotations into `274,198` distinct evaluation keys. Using the raw shipped `inchikey14` would have silently misscored or leaked `4,459` structures across splits.
- **Mass-verified adduct repair (`27,789` corrected rows)**: Comparing raw adduct strings against theoretical `(neutral_mass * mult + delta) / z` fixed `27,789` mislabeled ions (`12,778` in `pluskal_ms2`, `9,258` in `gnps`, `2,830` in `riken`, `1,208` in `msdial`, `1,206` in `mona`, `394` in `massbank`), leaving only `2.02%` (`51,295` rows) outside a 50 ppm window.
- **`timsTOF` alignment**: Test scans in `test.parquet` (`1,213` spectra over `400` molecules, median `3.0` scans/molecule, `81.4%` positive mode) are 100% Bruker `timsTOF`, led by `[M+H]+` (`959`) and `[M-H]-` (`193`). Inside `train.parquet`, `enveda-180` (`1,153,785` scans, `182,941` keys) and `enveda-np-examples` (`1,184` scans, `250` keys) supply `1,154,969` native `timsTOF` scans (`183,191` keys).

## The frozen 3-tier zero-leak benchmark

Auditing library chemistry against the open natural-product catalogs revealed an important split in `train.parquet`. The largest `timsTOF` block, `enveda-180` (`182,941` molecules), behaves like a synthetic screening set (`0.0%` glycosides and only `0.1%`, or `254`, overlapping COCONUT, PubChemLite, or ChEBI). By contrast, `enveda-np-examples` (`250` `timsTOF` compounds, `12.4%` glycosides) has `99.6%` overlap (`249/250`), alongside `MassBank` (`84.4%`), `MoNA` (`77.6%`), `RIKEN` (`71.3%`), and `GNPS` (`39.0%`). Running an initial zero-spectra check blindly over `enveda-180` confirmed only `0.3%` catalog recall (`4/1,200`), blinding ranker selection.

I calibrated the frozen 5-fold, `2,000`-molecule benchmark (`6,836` query spectra, median `4.0` scans/molecule, `32.4%` glycoside motifs) so every tier tests its true chemical regime under zero-leakage excision:

| Validation Tier | Molecules (5x400) | Excision and Leakage Guarantee | Signal Measured |
| :--- | :---: | :--- | :--- |
| **Bench A (Library-Known)** | 400 (`80/fold`) | Hold out `timsTOF` query scans (`enveda-180`); keep distinct reference scans in library | Cross-CE / cross-adduct matching and Rank-1 confidence gating |
| **Bench B (Zero-Spectra Open-Catalog)** | 1,200 (`240/fold`) | `503` `timsTOF` open-catalog queries (`249` `enveda-np-examples` + `254` `enveda-180`) + `697` `MassBank`/`MoNA`/`RIKEN`/`GNPS`/`pluskal_ms2`; **100% of query spectra excised** + train-only candidates blocked | Mass/formula lookup, analog propagation, FPNet, `DreaMS`, `GLACIER` |
| **Bench C (Scaffold-Disjoint Open)** | 400 (`80/fold`) | Entire **Bemis-Murcko scaffold** excised from fold training spectra + train-only candidates blocked | Out-of-distribution generalization across unseen scaffolds |

My primary offline metric weights all three regimes (`Composite MRR@25 = 0.25 * Bench A + 0.55 * Bench B + 0.20 * Bench C`), and I also track the pure Bruker `timsTOF` slice inside Bench B separately alongside an explicit Prior-Included ablation to measure catalog-popularity inflation.

## Cycle 0 and Cycle 1: Multi-spectrum library physics to 1.13M open universe rankers

In **Cycle 0**, I packed all `2,539,608` spectra (`82,889,678` peaks) into contiguous Numba arrays and evaluated five pooling engines in `12.4s`. All five scored exactly `0.0000` on Bench B and Bench C (confirming zero leakage), while unweighted [Spectral Entropy similarity](https://www.nature.com/articles/s41592-021-01331-z) (`C0_Entropy_MaxPool`) jumped to `Bench A MRR = 0.8620` (`79.75%` Top-1, `97.25%` Recall@25), outperforming Modified Cosine (`0.7811`) by `+0.0809` MRR and disagreeing on `18.45%` of Top-1 predictions. Neutral-Loss cosine (`0.7651`) disagreed on `33.30%`, showing strong complementarity despite lower standalone rank precision. Residual Archaeology pinpointed positive-mode acquisitions (`0.822` vs `0.914` negative-only) and multi-scan ambiguous compounds (`>= 3` scans, `0.790`) as the main library failure modes.

In **Cycle 1**, I assembled a `1,130,944`-structure Zero-NIST Open Candidate Universe deduplicated on canonical `metric_key` (`Train`: `274,115`, COCONUT 2.0: `436,389`, PubChemLite CC0: `385,693`, ChEBI + LIPID MAPS: `93,783`), computed packed `Morgan2048` and `MACCS` bitvectors, verified shared-average rank tie invariance (`method="average"`) on zero-library Bench B queries, and blocked train-only candidates (`n_open_sources == 0`) on excised folds. Sub-ppm multi-adduct pool generation retrieved **`99.8%`** of Bench A, **`95.8%`** of Bench B (`1,149/1,200`, median pool size `121`), and **`85.2%`** of Bench C (`341/400`).

| Contender (5-Fold Zero-Leak OOF) | Composite MRR@25 | Bench A | Bench B (timsTOF) | Bench C | Recall@25 | 300-Slice ELO |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `C0_ModCosine_MaxPool` | `0.19528` | `0.7811` | `0.0000` (`n/a`) | `0.0000` | `18.95%` | `-407` |
| `C0_Entropy_MaxPool` | `0.21550` | `0.8620` | `0.0000` (`n/a`) | `0.0000` | `19.45%` | `1097` |
| `C1_AnalogProp_Pure` | `0.30048` | `0.8156` | `0.1125` (`0.0572`) | `0.1734` | `58.33%` | `1441` |
| `C1_Linear_LogOdds_PriorFree` | `0.42278` | `0.7630` | `0.2955` (`0.2937`) | `0.3475` | `81.10%` | `1752` |
| `C1_CatBoost_YetiRank_PriorFree` | `0.48809` | `0.8506` | `0.3580` (`0.4105`) | `0.3926` | `82.68%` | `2098` |
| `C1_XGB_RankNDCG_PriorFree` | `0.49166` | `0.8421` | `0.3646` (`0.4100`) | `0.4030` | `82.22%` | `2315` |
| `C1_LGBM_LambdaRank_PriorFree` | `0.49364` | `0.8586` | `0.3612` (`0.3985`) | `0.4016` | `81.05%` | `2418` |
| **`C1_MetaBlend_PriorFree` (`[0.6, 0.1, 0.3]`)** | **`0.49702`** | `0.8528` | **`0.3689` (`0.4143`)** | **`0.4047`** | `82.17%` | **`2834` (`90.6%` win)** |
| `C1_LGBM_WithPriors_Ablation` *(Rejected Bias)* | `0.74622` | `0.8414` | `0.6884` (`0.6996`) | `0.7862` | `94.35%` | `3229` |

Two findings stand out clearly in the zero-leak comparison and paired ELO duels:

![CASMI 2026 Tier Progression and Residual Archaeology](./assets/casmi26_cv_vs_tier_archaeology.png)

Pure Tanimoto analog voting (`0.30048`) misses subtle substructure, formula-adduct consensus, and fragment neutral-loss interactions (`162.05`, `132.04`, `79.96` Da). Learning `47` strictly Prior-Free physics, analog, and shared-rank features lifts Composite MRR by `+0.1965` (`0.49702`), reaching `0.4143` MRR on zero-spectra `timsTOF` queries and `0.4047` on unseen scaffolds (`2834` ELO, `90.6%` win rate across `23,400` 50%-molecule slice duels).

![CASMI 2026 Pareto Frontier and Bradley-Terry ELO Arena](./assets/casmi26_pareto_elo_arena.png)

Nested out-of-fold optimization selected weights `[0.6, 0.1, 0.3]` (`LGBM / CatBoost / XGB`) with hard Rank-1 lock disabled (`0.49702` vs `0.49463`), while adding four catalog-membership flags (`WithPriors_Ablation`) boosted offline score artificially to `0.74622` (`+0.249` fake CV) because reference compounds in MassBank, MoNA, and ChEBI are curated natural products compared to rare isomers in mass windows. Exporting strictly **Prior-Free** native boosters guarantees my `v1` baseline transfers honestly to hidden competition molecules.

## Submission v1: Verified Offline Public LB Anchor

My first Code-Competition entry, `arkaung/casmi26-v1-zero-leak-baseline` (`version=2`, submission `ref 59426004`), cleared the offline CPU Kaggle runtime cleanly with pinned `RDKit 2026.03.3` and scored **`0.119` Public LB (`MRR@25`)**. On the visible `400`-molecule test preview, inference finished in `567.3s` with cached Numba pool retrieval across `1.13M` open-catalog molecules, leaving wide headroom under Kaggle's `9`-hour CPU ceiling and saving GPU quota for deep spectral architectures.

![Enveda CASMI 2026 Public Kaggle LB vs Zero-Leak 3-Tier Validation](./assets/casmi26_kaggle_climb.png)

Comparing the `0.119` Public LB score against my local benchmarks tells an unmistakable story. While my calibrated 3-tier validation hits `0.85282` on `Bench A` (known training molecules) and `0.36886` on `Bench B` (held-out molecules inside curated open catalogs), those numbers assume curated natural-product coverage. Remember from my split audit earlier that the held-out synthetic and dark-matter subsets (`enveda-180`) only overlapped our `1.13M` curated universe at `0.1%` (`254 / 182,941`). When test compounds step outside MassBank, COCONUT, and PubChemLite or lack close spectral analogs in the training set, an open-catalog tree ranker hits a hard retrieval ceiling. That `0.119` anchor tells me exactly where to aim Cycles 2 through 5: widen exact-mass candidate recall into full `105.9M` PubChem and de novo chemical space, and replace analog-dependent heuristics with learned neural spectrum-to-structure encoders (`FPNet`, `DreaMS`, `GLACIER`, `ICEBERG`, and `Spec2Mol`).

### Multi-cycle experimental roadmap

1. **Cycle 0 (Multi-Spectrum Library Engine)**: Complete (`Bench A Entropy = 0.8620`, zero leak confirmed).
2. **Cycle 1 (`v1` Offline Kaggle Anchor)**: Complete (`0.49702` Prior-Free Composite CV, **`0.119` Public LB**, `1.13M` open catalog + 3-family GBDT MetaRanker verified end-to-end).
3. **Cycles 2 to 5 (Multi-Backend Swarm)**: Launching now from the `v1` baseline: MassSpecGym-style `FPNet` (`6,930`-bit spectral fingerprint prediction), self-supervised `DreaMS` representations, `GLACIER` and `ICEBERG` forward simulation, `Spec2Mol`, `105.9M` PubChem mass expansion for out-of-catalog retrieval, analog de novo synthesis, and Bradley-Terry ELO evolution across L4 and Kaggle runtimes.

---

Real-time telemetry, active worker progress, Residual Archaeology error pockets, and leaderboard climbs stream continuously in [CASMI 2026 Live](#casmi26-live).
