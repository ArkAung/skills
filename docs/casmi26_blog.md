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

Pure Tanimoto analog voting (`0.30048`) misses subtle substructure, formula-adduct consensus, and fragment neutral-loss interactions (`162.05`, `132.04`, `79.96` Da). Learning `47` strictly Prior-Free physics, analog, and shared-rank features lifts Composite MRR by `+0.1965` (`0.49702`), reaching `0.4143` MRR on zero-spectra `timsTOF` queries and `0.4047` on unseen scaffolds (`2834` ELO, `90.6%` win rate across `23,400` 50%-molecule slice duels). Nested out-of-fold optimization selected weights `[0.6, 0.1, 0.3]` (`LGBM / CatBoost / XGB`) with hard Rank-1 lock disabled (`0.49702` vs `0.49463`), while adding four catalog-membership flags (`WithPriors_Ablation`) boosted offline score artificially to `0.74622` (`+0.249` fake CV) because reference compounds in MassBank, MoNA, and ChEBI are curated natural products compared to rare isomers in mass windows. Exporting strictly **Prior-Free** native boosters guarantees my `v1` baseline transfers honestly to hidden competition molecules.

## Submission v1: Verified Offline Public LB Anchor

My first Code-Competition entry, `arkaung/casmi26-v1-zero-leak-baseline` (`version=2`, submission `ref 59426004`), cleared the offline CPU Kaggle runtime cleanly with pinned `RDKit 2026.03.3` and scored **`0.119` Public LB (`MRR@25`)**. On the visible `400`-molecule test preview, inference finished in `567.3s` with cached Numba pool retrieval across `1.13M` open-catalog molecules, leaving wide headroom under Kaggle's `9`-hour CPU ceiling and saving GPU quota for deep spectral architectures.

![Enveda CASMI 2026 Public Kaggle LB vs Zero-Leak 3-Tier Validation](./assets/casmi26_kaggle_climb.png)

Comparing the `0.119` Public LB score against my local benchmarks tells an unmistakable story. While my calibrated 3-tier validation hits `0.85282` on `Bench A` (known training molecules) and `0.36886` on `Bench B` (held-out molecules inside curated open catalogs), those numbers assume curated natural-product coverage. Remember from my split audit earlier that the held-out synthetic and dark-matter subsets (`enveda-180`) only overlapped our `1.13M` curated universe at `0.1%` (`254 / 182,941`). When test compounds step outside MassBank, COCONUT, and PubChemLite or lack close spectral analogs in the training set, an open-catalog tree ranker hits a hard retrieval ceiling.

## Cycle 2: Unified 10,226-Bit Multi-Modal Swarm, Physical Simulators, and 105.9M PubChem

After verifying the `0.119` CPU anchor, I unified the entire modeling stack around Zero-NIST assets sharing a canonical **`10,226`-bit** molecular fingerprint space: `casmi26-v2-pool` (`710,701` structures), MassSpecGym-style `FPNet`, `DreaMS`, `ICEBERG` + `GLACIER`, `105.9M` memory-mapped PubChem Channel B, and my new **`MSCP-FPNet`** and **`IsoDiff-Net`** architectures. (I audited and dropped `casmi26-fp-models-v2` immediately once byte inspection showed its checkpoints output an incompatible `6,930`-bit projection.)

To measure every addition without leakage, I built `spec128` CSR storage over all `2,539,608` spectra (`107,298,967` peaks, `858.4 MB`) and froze **`CASMI26-Bench-V2`** across `1,450` zero-leak molecules: `1,200` identity-disjoint Fold-0 compounds (`600` Bruker `timsTOF`, `967` low-citation `LowCit_Novel`) paired with all `250` Fold-Safe natural products (`enveda-np-examples`). Intersection checks verified **zero** molecule overlap against all `1,982,256` Fold-Safe training spectra (`219,152` keys). Top-160 window retrieval reached **`1,449 / 1,450` (`99.93%`)** recall before reranking.

### MSCP-FPNet: Multi-Scan Cross-Polarity Transformer and Orthogonality Gate

Existing spectrum-to-fingerprint backbones merge spectra within a single polarity and truncate or average away weak diagnostic ions. I designed **`MSCP-FPNet`** (`42,606,271` parameters, `85.25 MB` FP16 checkpoint) to jointly ingest up to `8` scans per molecule (`128` peaks/scan) across positive and negative modes and collision energies, tokenizing exact `m/z`, neutral loss, and sub-mDa mass defects via multi-scale sinusoidal encodings. Three heads train jointly on `bfloat16` L4: linear fingerprint logits (`Head A`, `10,226` bits), elemental counts (`Head B`), and a `256`-d contrastive isomer bi-encoder (`Head C`).

I enforced a strict Fold-Safe orthogonality gate before running full training: the new model had to improve over strong `FPNet_fold0` across **all three** held-out slices simultaneously. After `2,914` steps (`1,084.5s` on L4), `Head C` lifted standalone MSCP from `0.70547` to `0.72121` on `Slice_ID_Fold0`, and blending `FPNet_fold0 + 0.25*HeadA + 0.15*HeadC` cleared every slice cleanly: `0.79280 -> 0.81114` on `Slice_ID_Fold0` (`Top-1: 68.5% -> 71.1%`), `0.55547 -> 0.57161` on `Slice_NP250_FoldSafe` (`Top-1: 37.6% -> 39.6%`), and `0.82483 -> 0.84145` on `Slice_LowCit_Novel`. Full training on `274,178` molecules (`2,539,303` scans) converged cleanly in `1,320.3s` (`loss = 2.1788`, contrastive accuracy `0.6836`).

### Debugging DreaMS FP16 NaNs and Python 3.13 Physical Simulation Isolation

Running `c2_eval_swarm.py` on Colab L4 uncovered two subtle systems failures before any test prediction touched Kaggle:

1. **DreaMS `-1e9` attention overflow under FP16**: Using `torch.autocast("cuda", dtype=torch.float16)` around `DreaMS` silently overflowed the attention mask (`-1e9` in `dreams_minimal_model.py`), collapsing the `100,000`-spectrum quantized index down to `0.33 MB` of NaNs. Switching index construction to native `bfloat16` (saving a verified finite `94.4 MB` int8 cosine table) and running query inference in strict `float32` (with explicit guards for empty-fragment scans) eliminated NaNs across both L4 and Kaggle `T4`.
2. **Python 3.13 isolation for `ICEBERG` and `GLACIER`**: Main scoring requires pinned `rdkit==2026.03.3`, while `ICEBERG` and `GLACIER` checkpoints require `rdkit==2025.03.6` with only `cp312` wheels bundled inside `casmi26-iceberg/wheels/`. I built an automated isolated environment (`/tmp/ice_site`) combining pure-Python `.whl.ice` wheels with the `cp313` wheel for `rdkit==2025.03.6`. Both physical forward simulators ran cleanly via subprocess isolation under Python 3.13, scoring **`616 / 1,226`** covered Bench-V2 molecules (`51.66 pred/s`) with `ICEBERG` and **`1,225 / 1,226` (`99.92%`, `117.31 pred/s`)** with `GLACIER`.

![CASMI 2026 Cycle 2 Bench-V2 Ablation Cascade and L4 Compute Economics](./assets/casmi26_c2_ablation_and_cost.png)

Across `1,450` Bench-V2 molecules and `300` stratified bootstrap ELO duels, stacking `6`-family features (`FPNet`, `MSCP-FPNet`, `DreaMS` top-24 Tanimoto propagation, intra-formula `casmi.frag`, glycoside/acyl neutral-loss physics, and calibrated `105.9M` PubChem priors) across `4` model families (`0.35 LightGBM + 0.20 CatBoost + 0.20 XGBoost + 0.25 IsoDiff-Net`, a formula-masked dual-attention listwise set-transformer) and physical forward reranking pushed Composite Bench-V2 MRR@25 from `0.69081` (`FPNet_Fold0`) to **`0.90582`** (`+0.21501` MRR, `84.48%` Top-1). Out-of-pool evaluation over `1.94M` PubChem candidates on `NP-250` rose from `0.29229` (prior-free) to **`0.88910`** at `0.25` prior weight. Micro-benchmarking `MSCP-FPNet` inference over `400` molecules measured **`0.343s`** on L4 GPU vs **`14.635s`** on CPU (**`42.66x` speedup**, `0.00026 CU` per `400` molecules).

| Cycle 2 Contender (Zero-Leak `CASMI26-Bench-V2`, n=1,450) | Composite Bench-V2 | `ID_Fold0` (`timsTOF`) | `NP250_FoldSafe` | `LowCit_Novel` | Top-1 Acc | 300-Slice ELO |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `C2_MSCP_FPNet_FoldSafe` | `0.58664` | `0.7058` (`0.7745`) | `0.4301` | `0.7383` | `52.90%` | `1800` |
| `C2_FPNet_Fold0` *(Neural Anchor)* | `0.69081` | `0.7928` (`0.8648`) | `0.5555` | `0.8248` | `63.17%` | `3536` |
| `C2_DualFP_Ensemble` | `0.69085` | `0.7985` (`0.8692`) | `0.5483` | `0.8313` | `64.55%` | `3686` |
| `C2_IsoDiff_PriorFree` | `0.72788` | `0.8342` (`0.9053`) | `0.5864` | `0.8689` | `69.52%` | `4361` |
| `C2_LGBM_PriorFree` | `0.74900` | `0.8530` (`0.9212`) | `0.6109` | `0.8860` | `72.35%` | `4878` |
| `C2_4Fam_MetaBlend` `[0.35, 0.2, 0.2, 0.25]` | `0.88038` | `0.8775` (`0.9229`) | `0.8794` | `0.8911` | `80.28%` | `6356` |
| `C2_MetaBlend_Plus_ICE` | `0.88507` | `0.8862` (`0.9346`) | `0.8794` | `0.8992` | `81.38%` | `6877` |
| `C2_MetaBlend_Plus_GL` | `0.90231` | `0.8970` (`0.9345`) | `0.9062` | `0.9048` | `83.72%` | `7307` |
| **`C2_FullSwarm_ICE_GL`** | **`0.90582`** | **`0.9017` (`0.9393`)** | **`0.9083`** | **`0.9094`** | **`84.48%`** | **`7715` (`99.7%` win)** |

![CASMI 2026 Cycle 2 Pareto Balance and 300-Slice Bradley-Terry ELO Arena](./assets/casmi26_pareto_elo_arena.png)

I packaged the full Cycle 2 pipeline (`34` files, `315.9 MB` zipped dataset `arkaung/casmi26-v2-frontier-models` including INT8 `DreaMS`, `368,910`-spectrum compact `v2_lib`, `MSCP-FPNet-Full`, and 20 cross-validated GBDT + `IsoDiff-Net` checkpoints), verified `PubChemChannelB` on CUDA (`[UNIT-TEST OK]`), and cleared the `400`-molecule end-to-end GPU dry-run in `560.3s` (`ICEBERG`: `162/162` covered mols in `252.4s`, `GLACIER`: `162/162` covered mols in `156.3s`, `10,000` valid SMILES, `25/25` unique tautomer-canonical RDKit `2026.03.3` keys per molecule). Kernel `arkaung/casmi26-v2-frontier-multimodal-swarm` (`version=1`) is currently queued for Kaggle `T4` execution ahead of `v2` submission, while Cycle 3 launches on L4 to directly attack same-formula isomer separation and negative-mode blind spots (`MSCP-FPNet-v2` + `FragCross-Net`).

### Multi-cycle experimental roadmap

1. **Cycle 0 (Multi-Spectrum Library Engine)**: Complete (`Bench A Entropy = 0.8620`, zero leak confirmed).
2. **Cycle 1 (`v1` Offline Kaggle Anchor)**: Complete (`0.49702` Prior-Free Composite CV, **`0.119` Public LB**, `1.13M` open catalog + 3-family GBDT MetaRanker verified end-to-end).
3. **Cycle 2 (`v2` Multi-Modal + `105.9M` PubChem + Physical Simulators)**: Offline training, `1,450`-mol Bench-V2 (`0.90582` MRR@25, `7715` ELO), `42.66x` compute bench, `315.9 MB` dataset, and `560.3s` L4 dry-run complete; Kaggle `T4` kernel queued for `v2` submission.
4. **Cycle 3 (Hard-Isomer Fine-Tuning & Cross-Modal Polarity Coverage)**: Active on Colab L4: training same-formula hard-isomer contrastive `MSCP-FPNet-v2` and all-polarity `FragCross-Net` (`> 2,000 cands/s`) while auditing Zero-Leak `Spec2Mol` features.
5. **Cycles 4 to 5 (De Novo Mutation & Test-Time Evolutionary Compute)**: Formula-constrained molecular graph editing over `DreaMS`/`PubChem` hits and test-time ensemble temperature co-evolution.

---

Real-time telemetry, active worker progress, Residual Archaeology error pockets, and leaderboard climbs stream continuously in [CASMI 2026 Live](#casmi26-live).
