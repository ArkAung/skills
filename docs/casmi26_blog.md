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

Before submitting any code notebook against my 5-per-day quota, I evaluate every candidate generator and ranker on the frozen 5-fold, `2,000`-molecule (`5,416` query spectra, median `3.0` per molecule, `81.0%` positive polarity) Bruker `timsTOF` suite drawn exclusively from `enveda-180` and `enveda-np-examples`:

| Validation Tier | Molecules (5x400) | Excision and Leakage Guarantee | Signal Measured |
| :--- | :---: | :--- | :--- |
| **Bench A (Library-Known)** | 400 (`80/fold`) | Hold out `timsTOF` query scans; keep distinct reference scans in library | Cross-CE / cross-adduct matching and Rank-1 confidence gating |
| **Bench B (Zero-Spectra Retrieval)** | 1,200 (`240/fold`) | **100% of query `metric_key` spectra excised** from libraries and fold training sets | Mass/formula lookup, analog Tanimoto, FPNet, `DreaMS`, `GLACIER` |
| **Bench C (Scaffold-Disjoint / Novel)** | 400 (`80/fold`) | Entire **Bemis-Murcko scaffold** excised from fold training spectra | Out-of-distribution generalization and analog de novo editing |

My primary offline selection metric weights all three regimes (`Composite MRR@25 = 0.25 * Bench A + 0.55 * Bench B + 0.20 * Bench C`), while every learning ranker trains in both **Prior-Free** and **Prior-Included** modes so I can isolate catalog bias explicitly.

### Multi-cycle experimental roadmap

1. **Cycle 0 (Multi-Spectrum Library Engine)**: I start with base-peak noise filtering, precursor masking, Modified Cosine, Weighted Spectral Entropy, Neutral-Loss cosine, and `timsTOF`-weighted pooling across all spectra of each molecule.
2. **Cycle 1 (Open Candidate Universe and Clean Baseline Ranker)**: I build a canonical `metric_key`-deduplicated COCONUT 2.0, PubChemLite, and Training structure universe with sub-ppm adduct consensus and spectral-analog Tanimoto propagation, train `LightGBM LambdaRank`, `CatBoost YetiRank`, and `XGBoost rank:ndcg`, and ship offline notebook submission `v1`.
3. **Cycles 2 to 5 (Multi-Backend Swarm)**: Once `v1` clears hidden-test verification, I scale to spectrum-to-fingerprint ensembles (`FPNet` + Peak-Set Transformer), self-supervised `DreaMS` representations, MassSpecGym-only `GLACIER` + `ICEBERG` forward simulation, analog-mutation de novo synthesis, and Bradley-Terry ELO meta-evolution across GPUs and Colab/Kaggle runtimes.

---

Real-time telemetry, active worker progress, Residual Archaeology error pockets, and leaderboard climbs stream continuously in [CASMI 2026 Live](#casmi26-live).
