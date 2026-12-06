# Enveda CASMI 2026: Identifying Unknown Natural Products from Tandem Mass Spectra

*For full cycle-by-cycle ablation tables, hyperparameters, debugging logs, and L4 GPU vs CPU compute benchmarks, see the [CASMI 2026 Experiment Log](./casmi26_log.html) ([Markdown](./casmi26_experiment_log.md)). For active worker telemetry, live submission status, and interactive Pareto / Elo-style ranking drill-downs, open the [CASMI 2026 Live Dashboard](./casmi26_live.html).*

---

## 1. Introduction: Identifying Molecules from Fragmentation Spectra

Suppose an extract from a medicinal plant shows promising biological activity, and a high-resolution mass spectrometer isolates a single unknown compound weighing `676.2367` Daltons (`Da`) with elemental formula `C33H40O15`. Knowing the elemental formula alone does not tell a chemist which molecule sits in the vial. Hundreds or thousands of chemically valid structures share the exact same atomic composition, differing only in how atoms are connected (**constitutional isomers**) or arranged in three dimensions (**stereoisomers**), yet exhibiting completely different biological activity.

Resolving an unknown molecular structure directly from experimental fragmentation measurements is the central challenge of the [Enveda CASMI 2026 competition](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra) (Critical Assessment of Small Molecule Identification). Given only experimental tandem mass spectrometry (`MS/MS`) scans and precursor ion properties (mass-to-charge ratio, polarity, adduct type, and collision energy) for an unknown small molecule, a predictive system must return an ordered list of up to `25` candidate **Simplified Molecular Input Line Entry System (`SMILES`)** strings ranked from most to least likely, evaluated by **Mean Reciprocal Rank at 25 (`MRR@25`)**.

Why is this harder than standard supervised classification? First, a mass spectrometer never photographs a 2D molecular graph; it measures only the masses and relative intensities of charged fragments produced when the molecule shatters in a vacuum. Second, two completely different isomers can share identical precursor masses to within `0.0001 Da`, while the exact same molecule produces noticeably different fragmentation spectra when measured under different collision energies, ionisation polarities, or instruments. Third, real discovery batches mix three fundamentally incompatible regimes: compounds whose reference spectra already exist in public libraries, known chemical structures that have never had a reference `MS/MS` spectrum recorded before, and genuinely novel molecular scaffolds absent from spectral libraries altogether.

This article investigates how to build and honestly evaluate a multi-stage molecular identification pipeline across `2,539,608` training spectra (`82,889,678` fragment peaks) spanning `274,198` canonical structures. Specifically, it examines why conventional spectral library matching fails on unseen compounds, how candidate retrieval creates a hard recall ceiling, why weaker standalone models (such as neutral-loss matching, multi-scan encoders, and neural set rankers) still improve an ensemble through residual diversity, how forward physical spectral simulators separate exact-mass isomers, and why offline validation scores can diverge sharply from external leaderboard performance when catalogue priors or pretraining overlaps leak into evaluation.

### Summary of Internal Validation vs. External Competition Results

Because internal benchmarks evolved as leakage audits closed loopholes, offline scores and external Kaggle submissions must be read side by side rather than as a single curve:

| Evaluation | Result (`MRR@25`) | Status & Context |
| :--- | :--- | :--- |
| **Initial public leaderboard submission (`v1`)** | **`0.119`** (Rank `6541 / 6997`) | **Submitted external result** — prior-free CPU baseline (`1.13M` pool, no PubChem fallback, no forward simulators) |
| **Cycle 1 offline benchmark (`Bench V1`, prior-free MetaBlend)** | `0.49702` | **Internal validation** — 2,000-molecule zero-leak 3-tier split (`Bench A = 0.85282`, `Bench B = 0.36886`, `Bench C = 0.40471`) |
| **Cycle 2 offline benchmark (`Bench V2`)** | `0.74900` (prior-free) / `0.90582` (full swarm) | **New offline benchmark** — 1,450-molecule zero-leak split (`710k` pool + `105.9M` PubChem + `ICEBERG`/`GLACIER`); not directly comparable to `Bench V1` |
| **Cycle 2 competition submission (`v2`, CPU fallback)** | **Pending scoring** (`ref=59457362`) | **Submitted external kernel** — audited clean (`400` rows, `3,225` PubChem rescues); T4 GPU queue timeout forced CPU fallback with `0/400` forward simulators |

---

## 2. Understanding Tandem Mass Spectrometry

Before introducing machine learning, it helps to build a physical mental model of what a tandem mass spectrometer actually measures. Liquid chromatography tandem mass spectrometry (`LC-MS/MS`) separates compounds in a mixture over time and converts each neutral molecule (`M`) into an interpretable fragmentation barcode through four sequential steps:

1. **Ionisation and Adduct Formation**: A mass spectrometer can only steer and weigh charged particles, not neutral molecules. Inside the ionisation source, the neutral molecule (`M`) gains or loses a small charged species to form a **precursor ion** called an **adduct**. In **positive ionisation mode**, it commonly binds a proton (`[M+H]+`, adding `+1.0073 Da`) or a sodium ion (`[M+Na]+`, adding `+22.9892 Da`). In **negative ionisation mode**, it commonly loses a proton (`[M-H]-`, subtracting `1.0073 Da`) or pairs with a formate ion from the solvent (`[M+CH2O2-H]-`, adding `+44.9982 Da`). Consequently, two scans of the exact same molecule recorded under different adducts start from shifted precursor **mass-to-charge ratios (`m/z`)**. Any identification pipeline that compares precursor values without first subtracting the adduct mass shift will fail across modes.
2. **Precursor Isolation**: A mass filter (quadrupole) — and on trapped ion mobility time-of-flight (`timsTOF`) instruments, an ion mobility separation stage — isolates ions within one narrow precursor `m/z` window so that only one compound family enters the fragmentation chamber at a time.
3. **Collision-Induced Dissociation (Collision Energy)**: Selected precursor ions accelerate through neutral nitrogen or argon gas inside a collision cell. Increasing the **collision energy**, measured in electronvolts (`eV`), deposits more vibrational energy into chemical bonds: low energies (`10–20 eV`) selectively break weak outer linkages such as sugar-oxygen glycosidic bonds, whereas high energies (`50–80 eV`) shatter tougher aromatic and heterocyclic rings inside the core scaffold.
4. **Fragment Detection (`m/z` and Peak Intensity)**: A detector weighs the surviving charged **fragment ions** (`m/z`) and records their **relative peak intensity** normalised to the tallest peak (**base peak = 100%**). Because most small-molecule ions carry a single elementary charge (`z = 1`), the `m/z` difference between the precursor ion and a fragment peak directly reveals the mass of an uncharged piece that broke off — a **neutral loss**.

![How Tandem Mass Spectrometry Turns One Molecule into Complementary Fragment Signatures](./assets/casmi26_fig1_msms_and_real_spectrum.png)

Figure 1 illustrates this physical process using real training scans of a single flavonoid glycoside (canonical connectivity key `TZJALUIVHRYQQB`, formula `C33H40O15`, neutral monoisotopic mass `676.2367 Da`, represented across `12` scans in the dataset):

- **Low-energy positive scan (`[M+H]+` at `20 eV`, bottom left)**: The intact protonated precursor appears at `m/z 677.24` (`10.3%` relative intensity). The base peak (`100%`) appears at `m/z 531.19` — a neutral loss of exactly `146.06 Da`, the signature mass of a deoxyhexose (rhamnose) sugar ring. A second neutral loss of `162.05 Da` (one hexose/glucose ring) yields the core aglycone ion at `m/z 369.13` (`25.0%`). Every major peak spacing maps directly onto a real bond cleavage.
- **High-energy positive vs. negative scan (bottom right)**: Raising collision energy on the same `[M+H]+` ion to `60 eV` (upper blue trace) drives secondary fragmentation into the prenyl side chain (`-C4H8`, shifting the base peak to `m/z 313.07`). Meanwhile, switching to negative mode with a formate adduct at `50 eV` (`[M+CH2O2-H]-`, lower orange mirror trace) produces complementary deprotonated sugar-loss (`513.18`) and aglycone (`367.12`) ions.

Because a single molecule fragments differently across collision energies, polarities, and adducts, inspecting only one scan discards structural constraints visible in its sibling scans. Across the `400` blind public test molecules (`1,213` spectra total), each compound carries between `1` and `9` scans (median `3`), spanning `987` positive scans (`959` `[M+H]+`, `22` `[M+Na]+`) and `226` negative scans (`193` `[M-H]-`, `31` `[M+CH2O2-H]-`). Exploiting this multi-scan complementarity is a central design motivation throughout the pipeline.

---

## 3. Three Levels of Molecular Identification

An early dataset audit showed that quoting a single aggregate accuracy number hides almost everything scientifically interesting in CASMI. A realistic metabolomics test batch blends three fundamentally distinct identification problems in unknown proportions, which serve as the organising framework for every experiment in this study:

![Three Validation Regimes and Three Leakage Traps](./assets/casmi26_fig2_three_tiers_and_leakage.png)

- **Tier A — Known Reference Spectra**: At least one experimental `MS/MS` spectrum of the target molecule already exists in the training reference library, though typically acquired at a different collision energy, adduct (`[M+H]+` vs `[M+Na]+`), or instrument (`Orbitrap` vs `timsTOF`). For example, if `TZJALUIVHRYQQB` appears in training at `20 eV` and in test at `60 eV`, direct spectral comparison still recognises shared fragment ions. Tier A is fundamentally a **cross-condition recognition problem**.
- **Tier B — Known Structure, Unseen Reference Spectrum**: The target molecule's 2D chemical structure is already catalogued in open databases such as [PubChem](https://pubchem.ncbi.nlm.nih.gov/), [COCONUT](https://coconut.naturalproducts.net/) (Collection of Open Natural Products), or natural-product repositories, **but zero reference spectra exist for it in the training library**. Direct spectral lookup scores exactly `0.0000` here. For example, an unmeasured flavonoid listed in COCONUT shares its exact mass with dozens of isomers; identifying it requires translating experimental peaks into predicted substructures or simulating candidate spectra from 2D chemical graphs. Tier B tests **cross-modal structure-to-spectrum generalisation**.
- **Tier C — Unseen Molecular Scaffold**: Neither reference spectra nor closely related structural analogues from the same molecular scaffold exist in training. Under a scaffold-disjoint split (where entire **Bemis-Murcko molecular scaffolds** — the core ring systems and linkers defining a chemical family — are excised from training), memorising familiar scaffolds or copying nearest-neighbour training structures fails. Tier C tests **out-of-distribution structural generalisation** grounded in fragmentation physics, neutral-loss rules, and elemental bounds.

Throughout the rest of this article, results are interpreted across all three tiers separately: a method that shines on Tier A (`0.8620`) can score `0.0000` on Tiers B and C, and a feature that looks strong on Tier B natural products can fail on obscure Tier C screening molecules.

---

## 4. Building a Trustworthy Evaluation Framework

### Chemical Representations, Dataset Scale, and Preprocessing Audit

Before training any model, candidate molecules and spectra must be standardised into a single unambiguous chemical identity. Four cheminformatics concepts govern every split and score in CASMI:

- **Elemental Formula**: Counts of each atom type (e.g., `C33H40O15`). Multiple distinct molecules share one formula.
- **`SMILES` and Canonical `SMILES`**: A text notation encoding atoms and bonds as a string. Because the same molecule can be written starting from different atoms, different raw `SMILES` strings can represent the exact same molecule.
- **`Tautomers` and `InChIKey14` Structural Equivalence**: Some molecules rapidly interconvert protons between functional groups (e.g., keto-enol or imine-amine **tautomers**), producing two different SMILES drawings for the same equilibrium compound. The **International Chemical Identifier key (`InChIKey`)** is a 27-character hash of a molecular structure whose first 14 characters (**`InChIKey14`**) encode strictly the 2D atomic connectivity layer while ignoring stereochemistry and proton-shift charges. CASMI scores exact 2D connectivity by running the tautomer canonicaliser in [RDKit](https://www.rdkit.org/) (an open-source cheminformatics library) pinned to version `2026.03.3` before truncating to `InChIKey14`.
- **Adduct Correction**: Repairing mislabelled ionisation strings by checking observed precursor `m/z` against the theoretical neutral mass plus adduct mass shift.

Auditing the full competition training set (`train.parquet`) and blind test inputs (`test.parquet`) under pinned `RDKit 2026.03.3` revealed why preprocessing discipline matters before modelling:

| Dataset Statistic | Verified Count | Why It Matters Scientifically |
| :--- | :--- | :--- |
| Training `MS/MS` spectra | `2,539,608` | Provides cross-instrument (`Orbitrap`, Quadrupole Time-of-Flight [`QTOF`], `timsTOF`) and multi-energy training coverage |
| Total fragment peaks | `82,889,678` | Roughly `32.6` peaks per scan; drives the need for fast compact sparse indexing (`spec128`) |
| Unique raw `SMILES` -> canonical keys | `277,566` -> `274,198` | `4,459` strings (`1.606%`) drift in `InChIKey14` after tautomer canonicalisation — naive splitting leaks identical molecules |
| Repaired adduct labels | `27,789` rows | Mislabelled adducts shift inferred neutral mass by tens of Daltons, silently breaking candidate retrieval |
| Scans outside `50 parts per million (ppm)` precursor error | `51,295` (`2.02%`) | High-error precursor rows must be flagged in preprocessing so `+-10 ppm` candidate lookups do not miss true matches |
| Native `timsTOF` training scans | `1,154,969` (`183,191` keys) | Crucial because `100%` of the `400` public test compounds (`1,213` scans) are Bruker `timsTOF` acquisitions |

### Scoring Metric: `MRR@25` With a Concrete Example

For every unknown compound, all of its experimental scans are pooled together and scored as **one query per molecule** (rather than independently per spectrum). The evaluation metric is **Mean Reciprocal Rank at 25 (`MRR@25`)**:

1. Predicted `SMILES` strings are canonicalised to `InChIKey14` and deduplicated in order so at most 25 unique 2D structures are evaluated.
2. If the true `InChIKey14` sits at rank `r` (`1 <= r <= 25`), that molecule earns reciprocal rank `1 / r`:
   - **Rank 1**: `1 / 1 = 1.000`
   - **Rank 2**: `1 / 2 = 0.500`
   - **Rank 5**: `1 / 5 = 0.200`
   - **Rank 25**: `1 / 25 = 0.040`
   - **Rank 26+ (or absent)**: `0.000`
3. `MRR@25` is the arithmetic mean of these per-molecule reciprocal ranks across all `N` evaluation molecules.

Notice the steep nonlinearity: slipping just one position from Rank 1 to Rank 2 loses `0.50` `MRR` points — the same penalty as losing twelve Rank-25 predictions combined. Ranking the exact isomer at Rank 1 therefore matters far more than broad heuristic coverage.

### Three Concrete Leakage Traps

While building cross-validation (`CV`) splits to mirror Tiers A, B, and C, three concrete leakage mechanisms threatened to inflate offline scores artificially:

1. **Tautomer Key Drift (`1.61%` Silent Split Leak)**: Suppose keto and enol drawings of the same molecule carry different raw `inchikey14` strings in the shipped training table. Under a naive `inchikey14` split, one tautomer lands in training and its twin lands in validation, allowing a model to "recognise" an unseen test compound simply because its tautomer was memorised during training. Computing canonical `metric_key` once under pinned `RDKit 2026.03.3` (and shipping the exact wheel into Kaggle kernels) eliminated all `4,459` cross-fold tautomer leaks.
2. **Catalogue Popularity Bias (`+0.249` Fake CV Jump)**: Provenance analysis showed that `99.6%` (`249/250`) of `enveda-np-examples` natural products sit inside curated natural-product databases, compared with only `0.1%` (`254/182,941`) of `enveda-180` synthetic screening compounds. When I gave gradient-boosted trees just four binary catalogue-membership flags in Cycle 1, internal zero-spectra CV leapt from `0.4970` to `0.7462` (`+0.2492`). The trees learned a shortcut: whenever peaks are ambiguous between isomers, pick the famous catalogued natural product instead of reading the spectrum. When those priors were stripped out for an honest blind Kaggle probe (`v1`), Public Leaderboard (`LB`) landed at `0.119`.
3. **Pretrained Foundation Model Overlap (`Spec2Mol` Audit)**: Publicly pretrained spectral models often train on MassBank, Global Natural Products Social Molecular Networking (`GNPS`), or National Institute of Standards and Technology (`NIST`) mixtures that overlap validation folds. Auditing held-out molecules against [Spec2Mol](https://github.com/KavrakiLab/Spec2Mol) training coverage showed `100.0%` (`250/250`) of `Slice_NP250_FoldSafe` (the 250 fold-safe natural products) were genuinely unseen, whereas `93.83%` (`1,126/1,200`) of Fold-0 in-distribution (`ID_Fold0`) molecules and `94.21%` (`911/967`) of low-citation (`LowCit_Novel`) molecules had already appeared in `Spec2Mol` pretraining. Excluding `Spec2Mol` from Fold-0 prevented false optimism.

### Benchmark Versions and Why They Are Not Directly Comparable

As leakage audits hardened our splits and expanded our candidate universe, three distinct internal evaluation benchmarks were created. **Scores across `Bench V1`, `Bench V2`, and the Cycle 3 `50/50` gate cannot be plotted as a single continuous improvement curve** because molecule sets, pool coverage, and weighting changed between them:

| Benchmark Version | Molecules & Composition | Tier Coverage | Candidate Universe & Retrieval | Permitted Features / Priors | Evaluation Protocol & Comparability |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`Bench V1`** (Cycles 0–1) | `2,000` (`400` Tier A / `1,200` Tier B / `400` Tier C) | Explicit 3-tier split (`0.25*A + 0.55*B + 0.20*C`) | `1,130,944` unified catalogue (`99.75%` A / `95.75%` B / `85.25%` C pool recall) | Evaluated both **Prior-Free** (`47` features) and **With-Prior** ablation (`+4` flags, rejected) | 5-fold zero-leak `metric_key` CV; baseline anchor for library vs GBDT rankers |
| **`Bench V2`** (Cycle 2) | `1,450` (`1,200` `ID_Fold0` [`600` `timsTOF`, `967` `LowCit`] + `250` `NP250_FoldSafe`) | Mixes ID/analogues (`ID_Fold0`, `LowCit`) with zero-spectra `NP250` (`0.40*ID + 0.45*NP250 + 0.15*LowCit`) | `710,701` pool + `105.9M` PubChem (`1,449 / 1,450 = 99.93%` top-160 recall) | Evaluated both **Prior-Free** (`48` features) and **With-Prior** (`61` features incl. PubChem prior) | `Spec2Mol` excluded from Fold-0; **not comparable to `Bench V1`** due to higher pool recall and different molecule composition |
| **`C3 50/50 Gate`** (Cycle 3) | Same `1,450` molecules (`ID_Fold0` & `NP250_FoldSafe`) | Equal weighting: `0.50*ID_Fold0 + 0.50*NP250_FoldSafe` | Same `710,701` zero-leak fold pools | **Strictly Prior-Free** neural scoring only (no GBDT or catalogue flags) | Isolates pure neural fingerprint and contrastive isomer gains; re-weights `FPNet_fold0` from `0.6908` (`Bench V2`) to `0.6741` |

---

## 5. The Complete Identification Pipeline

Before examining individual models, Figure 3 shows how all components fit together into one end-to-end pipeline separating **candidate generation**, **candidate scoring**, and **candidate ranking**:

![System Pipeline and MRR@25 Scoring Rule](./assets/casmi26_fig3_pipeline_architecture.png)

- **Stage 0 — Query Pooling and Precursor Repair**: All `MS/MS` scans belonging to one `molecule_id` are grouped together. Adduct labels are reconciled against theoretical ion masses, neutral precursor mass is inferred, and anomalous precursor errors (`> 50 ppm`) are flagged before candidate lookup.
- **Stage 1 — Candidate Generation (Retrieval)**: Brute-force neural simulation across `100M+` molecules per query is computationally impossible within competition time limits. Stage 1 therefore slices a neutral monoisotopic mass window (`+-10 ppm`, matching instrument mass accuracy) out of a pre-indexed `710,701`-molecule unified pool (combining training structures, public spectral references, and natural-product catalogues) and retains up to `160` candidates per query. On `Bench V2`, this Stage 1 pool captures `1,449 / 1,450` true answers (**`99.93%` recall ceiling**). When a screening query misses the local pool, a second memory-mapped index over `105.9M` PubChem structures injects fallback candidates (`3,225` PubChem rescues across `400` public test queries during Kaggle `v2`). Crucially, **candidate generation caps everything downstream**: no Stage 3 ranker can identify a molecule absent from Stage 1.
- **Stage 2 — Candidate Scoring (Multi-Modal Evidence)**: Every `(query, candidate)` pair in the retrieved slate receives orthogonal evidence signals across four paradigms:
  1. *Spectral library similarity* (`Spectral Entropy`, `Modified Cosine`, `Neutral-Loss similarity`, and pretrained [`DreaMS`](https://github.com/pluskal-lab/DreaMS) embeddings) — strong when reference or close-analogue spectra exist, blind on novel scaffolds.
  2. *Predicted molecular fingerprints* (`FPNet`, `MSCP-FPNet`) — predicts substructure bits from peaks to match candidate graphs without requiring reference spectra, though bit compression blurs subtle bond-cleavage isomers.
  3. *Forward physical spectral simulation* ([`GLACIER`](https://arxiv.org/html/2606.29161v1), [`ICEBERG`](https://iceberg-ms.mit.edu/)) — predicts synthetic fragmentation spectra directly from each candidate's 2D graph to separate exact-mass isomers, at high GPU compute cost.
  4. *Physical and elemental consistency* (neutral mass `ppm` error, double-bond equivalents, formula plausibility, conserved neutral losses).
- **Stage 3 — Candidate Ranking and Top-25 Deduplication**: Listwise gradient-boosted decision tree (`GBDT`) rankers (`LightGBM`, `CatBoost`, `XGBoost`) and `IsoDiff-Net` (a set-transformer comparing competing candidates relative to each other) combine Stage 2 evidence into a single ordered slate. An explicit **Rank-1 lock guard** preserves direct spectral matches only when library cosine confidence exceeds `0.96` with a score margin `>= 0.08`, and final outputs are deduplicated by canonical `InChIKey14` into 25 submission slots.

---

## 6. Discovery 1 — Starting With Conventional Spectral Similarity

**Question**: How far can established, training-free spectral matching methods take us across Tiers A, B, and C, and where do they break?

**Method**: On `Bench V1` (`2,000` molecules across Tiers A, B, and C), we packed all `2,539,608` reference spectra into contiguous arrays and benchmarked three classical similarity rules in `12.4s`:

1. **Modified Cosine (`C0_ModCosine`)**: Shifts fragment peak `m/z` values by the precursor mass difference between query and reference so structurally related molecules sharing a core scaffold align even when a single substituent differs. It captures exact and shifted fragment overlaps, but degrades when peak intensity distributions skew across collision energies.
2. **Spectral Entropy (`C0_Entropy`)**: Applies Shannon information entropy to normalised peak intensities so that dense, noisy low-intensity peaks do not overwhelm diagnostic high-information fragments. It is robust across instrument noise (`Orbitrap` vs `timsTOF`) and collision-energy drift, but still requires an experimental spectrum of the same molecule to exist in the library.
3. **Neutral-Loss Similarity (`C0_NeutralLoss`)**: Aligns `precursor_m/z - fragment_m/z` differences instead of raw fragment masses. Even if a molecule carries an unfamiliar mass shift on its core, losing identical functional groups (`146.06 Da` rhamnose, `162.05 Da` glucose) matches across analogues. Because different scaffolds can shed identical neutral losses, its standalone precision is lower, yet its predictions disagree with direct fragment matching on `33.30%` of queries (`orthog = 0.3330`).

**Result**:

| Baseline Method (`Bench V1`) | Tier A (Known Ref) | Tier B (Zero-Spec) | Tier C (Unseen Scaffold) | `Bench V1` Composite | Disagreement vs Entropy / Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `C0_ModCosine` | `0.78111` (`Top-1 = 70.0%`) | `0.00000` | `0.00000` | `0.19528` | Direct cosine baseline |
| `C0_NeutralLoss` | `0.76508` | `0.00000` | `0.00000` | `0.19127` | `33.30%` disagreement vs direct library |
| `C0_Entropy` | **`0.86199`** (`Top-1 = 79.75%`) | `0.00000` | `0.00000` | **`0.21550`** | `97.25%` Tier A Recall@25; `18.45%` diff vs ModCosine |

**Interpretation & Limitation**: `Spectral Entropy` solves Tier A well (`0.8620` MRR@25, `97.25%` Recall@25), outperforming `Modified Cosine` by `+0.0809`. Yet **every library matching rule scores `0.0000` on Tier B and Tier C** because zero reference spectra exist for those molecules. Residual analysis on Tier A also revealed weaker performance on positive-mode spectra (`0.8216` vs `0.9145` negative-only) and multi-scan queries (`>= 3` scans: `0.7897`).

**Next step**: To score anything above zero on Tiers B and C, Stage 1 must retrieve candidate structures from chemical catalogues even when their reference spectra are missing.

---

## 7. Discovery 2 — Finding Candidate Molecules and Retrieving Analogues

**Question**: If a target molecule has no reference spectrum in our library, can we retrieve it from open chemical catalogues and score it using molecular fingerprints and spectral analogues?

**Method**: We built a `1,130,944`-structure zero-leak open candidate universe (`Train` + `COCONUT 2.0` + `PubChemLite` + `ChEBI` + `LIPID MAPS`) indexed by neutral monoisotopic mass (`+-10 ppm`). Because raw graphs cannot be compared directly to peaks without a bridge, we introduced **molecular fingerprints** (`Morgan2048` circular atom-neighborhood bits and Molecular ACCess System [`MACCS`] structural keys) and **Tanimoto similarity** (the ratio of shared structural bits to total active bits between two molecules). Even when a target molecule lacks a reference spectrum, structurally similar **analogues** in the spectral library often share fragment peaks (`Modified Cosine` / `Neutral-Loss`), allowing **`AnalogProp`** to vote for candidate structures whose fingerprints have high Tanimoto similarity to top spectral analogues.

**Result**: Mass-window retrieval captured `99.75%` of Tier A, `95.75%` (`1,149/1,200`, median pool size `121`) of Tier B, and `85.25%` (`341/400`) of Tier C candidates. Pure analogue Tanimoto voting (`C1_AnalogProp`) lifted Tier B from `0.0000` to `0.11253`, Tier C from `0.0000` to `0.17337`, and `Bench V1` composite MRR@25 from `0.21550` (`Entropy`) to `0.30048` (`58.33%` Recall@25).

**Interpretation & Limitation**: Retrieving the right chemical neighbourhood is **not** the same as identifying the exact molecule. Pure Tanimoto voting knows a query resembles a flavonoid or alkaloid analogue (`58.33%` Recall@25), yet struggles to pick the exact isomer among dozens of structural siblings inside the same `+-10 ppm` mass window (`Tier B = 0.1125`).

**Next step**: Instead of relying on a single heuristic vote, we need supervised learning-to-rank models that fuse spectral-analogue scores, neutral-loss patterns, and predicted molecular fingerprints.

---

## 8. Discovery 3 — Learning to Rank Candidates and Why Complementary Evidence Matters

**Question**: Can learning-to-rank models combine individually weak signals (such as `Neutral-Loss` similarity and `Tanimoto` analogue propagation) with stronger fingerprint predictors to break through the `0.30` analogue ceiling without leaking catalogue popularity?

**Method**: Using `47` strictly **Prior-Free** features (analogue Tanimoto votes, `Spectral Entropy`, `Modified Cosine`, `Neutral-Loss` matches, formula plausibility, and predicted `10,226`-bit structural fingerprints) — while fixing tie-breaking leakage by replacing row-order ranks with shared-average ranks (`method="average"`) — we trained a linear pairwise baseline (`Linear LogOdds`) and three listwise gradient-boosted tree rankers (`LightGBM LambdaRank`, `CatBoost YetiRank`, `XGBoost rank:ndcg`) combined via nested out-of-fold weights (`[0.6, 0.1, 0.3]`). Notice why weaker standalone models (`C0_NeutralLoss` at `0.19127` and `C1_AnalogProp` at `0.30048`) still matter: because their errors are weakly correlated with direct spectral similarity (**residual diversity**), a tree ranker can cross-check whether a candidate supported by Tanimoto similarity *also* explains observed neutral losses.

**Result**:

| Model (`Bench V1`, 5-Fold Zero-Leak) | Tier A | Tier B (`timsTOF`) | Tier C | `Bench V1` Composite | Recall@25 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `C0_Entropy` (Library Only) | **`0.86199`** | `0.00000` | `0.00000` | `0.21550` | `19.45%` |
| `C1_AnalogProp` (Tanimoto Voting) | `0.81564` | `0.11253` | `0.17337` | `0.30048` | `58.33%` |
| `C1_Linear_LogOdds_PriorFree` | `0.76297` | `0.29555` | `0.34745` | `0.42278` | `81.10%` |
| `C1_CatBoost_YetiRank_PriorFree` | `0.85063` | `0.35802` | `0.39261` | `0.48809` | **`82.68%`** |
| `C1_XGB_RankNDCG_PriorFree` | `0.84207` | `0.36463` | `0.40299` | `0.49166` | `82.22%` |
| `C1_LGBM_LambdaRank_PriorFree` | `0.85864` | `0.36120` | `0.40159` | `0.49364` | `81.05%` |
| **`C1_MetaBlend_PriorFree`** (`[0.6, 0.1, 0.3]`) | `0.85282` | **`0.36886`** (`0.41428`) | **`0.40471`** | **`0.49702`** | `82.17%` |
| `C1_WithPriors_Ablation` *(Rejected)* | `0.84135` | `0.68844` | `0.78617` | `0.74622` | `94.35%` |

**Interpretation & Limitation**: Fusing orthogonal signals lifted `Bench V1` from `0.21550` (`Entropy`) and `0.30048` (`AnalogProp`) to **`0.49702`**, lifting Tier B (`0.0000 -> 0.3689`, `0.4143` on `timsTOF`) and Tier C (`0.0000 -> 0.4047`). Hard Rank-1 locking slightly hurt (`0.49463` vs `0.49702`), and adding four catalogue-popularity flags produced a fake `+0.2492` CV jump (`0.74622`) that we rejected to prevent overfitting to famous natural products. Even so, `Tier B` (`0.3689`) and `Tier C` (`0.4047`) remained less than half as accurate as `Tier A` (`0.8528`).

**Next step**: Improving zero-spectra performance requires richer neural representations that read fragment physics directly across multiple scans and expanded PubChem candidate coverage.

---

## 9. Discovery 4 — Learning From Multiple Experimental Scans (`MSCP-FPNet`)

**Question**: Standard spectrum-to-fingerprint encoders process one scan at a time and average predictions afterward. Can jointly attending across opposite polarities and stepped collision energies recover structural information lost when scans are scored independently?

**Method**: Before introducing the architecture, recall Figure 1: positive `20 eV` scans reveal intact sugar-loss cascades while negative `50 eV` scans isolate the core aglycone. Single-polarity encoders (`FPNet`, predicting a unified `10,226`-bit fingerprint vector from one scan) and self-supervised spectral embedding transformers ([`DreaMS`](https://github.com/pluskal-lab/DreaMS), pretrained on 201M spectra to output 1,024-d embeddings) score scans individually and average afterward. To model cross-scan interactions directly, I built the **Multi-Scan Cross-Polarity Fingerprint Network (`MSCP-FPNet`)**:

![MSCP-FPNet Conceptual Flow and Hard-Isomer Gate Progression](./assets/casmi26_fig4_mscp_architecture.png)

Conceptually, `MSCP-FPNet` processes up to `8` scans per molecule (`128` peaks/scan) through five stages:
1. **Multi-Scale Peak Tokenisation**: Each peak's exact `m/z`, precursor neutral loss, and sub-millidalton mass defect pass through sinusoidal Fourier encodings conditioned on polarity (`+`/`-`), adduct type, and collision energy (`eV`).
2. **Intra-Scan Transformer**: Extracts local fragmentation motifs within each individual scan.
3. **Cross-Scan Attention**: Exchanges information across all scans of the same molecule so positive sugar losses and negative aglycone peaks reinforce each other.
4. **Three Prediction Heads**: **Head A** predicts the `10,226`-bit fingerprint logits; **Head B** regresses elemental atom counts (`C, H, N, O, P, S`, halogens) to penalise wrong formulas; and **Head C** learns a `256`-d contrastive bi-encoder aligning multi-scan spectra with candidate molecular graphs.
5. **Hard-Isomer Contrastive Mining (`Cycle 3`)**: In Cycle 2, Head C trained with random in-batch negatives, which mostly differ in mass and heteroatoms and are easy to separate. In Cycle 3, `MSCP-FPNet-v2` replaced random negatives with online mining over `K = 16` **same-formula hard decoys**, forcing Head C to distinguish constitutional isomers sharing identical mass and elemental formula.

**Result**: Evaluated strictly prior-free on the zero-leak **`C3 50/50 Gate`** (`0.50*ID_Fold0 + 0.50*NP250_FoldSafe`):
- Hard-formula negative mining boosted standalone `MSCP-FPNet` by **`+0.0331`** (`0.5783 -> 0.6114`), lifting both `ID_Fold0` (`0.7219 -> 0.7554`) and unseen-spectrum `NP250` (`0.4346 -> 0.4673` / `0.4729` Head A+C).
- Standalone `MSCP-FPNet-v2` (`0.6114`) still trailed single-polarity `FPNet_fold0` (`0.6741` on `50/50`, `0.6908` under `Bench V2` weighting). Yet **blending `FPNet_fold0 + MSCP-FPNet-v2`** lifted the zero-leak neural ensemble from `0.6741` (`FPNet` alone) and `0.6871` (`FPNet + C2 MSCP`) up to **`0.6959`** (`+0.0217`, improving `ID_Fold0` `0.7928 -> 0.8164`, `NP250` `0.5555 -> 0.5753`, and `LowCit` `0.8248 -> 0.8465` simultaneously).

**Interpretation & Limitation**: `MSCP-FPNet` provides genuinely complementary cross-scan evidence that single-polarity `FPNet` misses, even though standalone `MSCP-FPNet` scores lower on its own. However, compressing spectra into `10,226` fingerprint bits still leaves exact-mass isomers with nearly identical predicted bit vectors. *(Implementation details — `42,606,271` parameters, `bfloat16` precision vs `float16` `DreaMS` overflow fixes, and full-data training runtime of `840.1s` on L4 GPU — sit in Section 15 and the Experiment Log.)*

**Next step**: If inverse peak-to-bit models cannot separate isomers whose substructure bits collide, can we reverse the direction and predict spectra directly from each candidate's 2D graph?

---

## 10. Discovery 5 — Predicting Spectra From Molecular Structures (Forward Physical Simulators)

**Question**: Given a candidate molecule's 2D chemical graph and experimental conditions (adduct and collision energy), can a neural simulator predict what its fragmentation spectrum should look like — and does comparing experimental spectra against simulated candidate spectra resolve exact-mass isomers?

**Method**: Consider two real `C11H12N4O3S` isomers from the training set (Figure 5, bottom left): `VLYWMPOKSSWJAL` (`[M+H]+ 281.0703`) and `FXHCNYQRORUGQO` (`[M+H]+ 281.0704`). Both share the exact same elemental formula, nearly identical precursor mass (`0.0001 Da` apart), and heavily overlapping ring fingerprints. Yet experimentally, `VLYWMPOKSSWJAL` fragments at `m/z 126.07`, `156.01`, and `124.09`, while `FXHCNYQRORUGQO` cleaves at `m/z 139.00`, `123.06`, and `97.08` — a fragment cosine similarity of just `0.0399`.

**Forward physical simulators** take each candidate's explicit 2D graph plus `(adduct, collision_energy)` as input and output a synthetic `m/z`-and-intensity spectrum, which is then matched against the unknown experimental query spectrum via cosine and entropy alignment:

![Forward Spectral Prediction and Exact-Mass Isomer Separation](./assets/casmi26_fig5_forward_simulation.png)

We integrated two neural fragmentation predictors from the [ms-pred](https://github.com/coleygroup/ms-pred) ecosystem inside an isolated Python 3.13 environment across the `1,226` multi-isomer query molecules in `Bench V2`:

1. **[`ICEBERG`](https://iceberg-ms.mit.edu/) (Two-Stage Fragment Graph Predictor)**: First predicts chemically plausible bond-cleavage sub-graphs and hydrogen rearrangements, then scores peak intensities. Because it explicitly models bond disconnections, its physical inductive bias is clean, **but its pretrained checkpoint supports protonated `[M+H]+` adducts only**, assuming positive protonation and leaving sodium, negative, and formate ions uncovered.
2. **[`GLACIER`](https://arxiv.org/html/2606.29161v1) (Single-Pass Object-Detection Fragmentation Predictor)**: Predicts multi-breakpoint fragment masses and intensities in a single forward pass conditioned on polarity and adduct across all major ionisation modes. While slightly less explicit about multi-step reaction pathways than `ICEBERG`, it covers almost every adduct encountered in natural products.

**Result**: Evaluated atop the 4-family meta-ranker (`C2_4Fam_MetaBlend`, `0.88038` `Bench V2`):
- Adding **`ICEBERG`** raised `Bench V2` composite from `0.88038` to `0.88507` (`ID_timsTOF` `0.9229 -> 0.9346`), **but left `NP250` completely unchanged (`0.8794 -> 0.8794`)** because `[M+H]+`-only support covered just `616 / 1,226` (`50.2%`) of multi-isomer molecules.
- Adding **`GLACIER`** reached `1,225 / 1,226` (`99.9%`) coverage and lifted `Bench V2` by **`+0.0219`** (`0.88038 -> 0.90231`), including `+0.0268` on `NP250` (`0.8794 -> 0.9062`).
- Pairing **both simulators (`ICEBERG + GLACIER`)** pushed `Bench V2` to **`0.90582` Composite MRR@25** (`84.48%` Rank-1 exact hit accuracy; `ID_Fold0 = 0.9017`, `timsTOF = 0.9393`, `NP250 = 0.9083`, `LowCit = 0.9094`).

**Interpretation & Limitation**: Simulator value comes from **adduct coverage plus physical bond-cleavage alignment**, not raw throughput (`117.3 pred/s` vs `51.7 pred/s` only matters insofar as it enables scoring top-48 candidates within budget). Their primary limitation is **inference latency on CPU**: when Kaggle GPU queues forced CPU execution in `v2`, heavy forward simulators could not run within time limits (`0/400` coverage).

**Next step**: Evaluate how all major ranking and representation model families behave individually vs together across `Bench V2`.

---

## 11. Discovery 6 — Exploring Advanced Model Architectures

Across Cycles 1–3, we tested several distinct model families rather than relying on one architecture. Each family targeted a specific bottleneck, and several revealed instructive negative or nuanced lessons:

| Model Family | Motivating Limitation & Mechanism | Independent Result | Ensemble Contribution & What Was Learned |
| :--- | :--- | :--- | :--- |
| **`Linear LogOdds`** (`Bench V1`) | Simple calibrated baseline over Stage 2 pairwise scores | `0.4228` (`Bench V1`) | Outperformed analogue voting (`0.3005`), proving feature combination works, but missed nonlinear interactions between neutral losses and fingerprint bits |
| **Listwise `GBDT`s (`LightGBM`, `CatBoost`, `XGBoost`)** | Capture nonlinear interactions among spectral, fingerprint, and physics features with listwise ranking objectives (`LambdaRank`, `YetiRank`, `rank:ndcg`) | `LightGBM` led standalone on both `Bench V1` (`0.4936`) and `Bench V2` (`0.7490` prior-free, `0.8819` with priors) | Strongest tabular rankers; `CatBoost` lagged `LightGBM` on `NP250` (`0.8333` vs `0.8816`), yet differing tree split geometry still aided ensemble stability |
| **`IsoDiff-Net` (Set-Transformer)** | Trees score each candidate row independently without seeing competing isomers in the same query slate. `IsoDiff-Net` applies formula-masked self-attention across all candidates in one query's slate | **Trailed `LightGBM` standalone** (`0.7279` vs `0.7490` prior-free; `0.8605` vs `0.8819` with priors) | **Added complementary value** (`25%` blend weight in `[0.35, 0.20, 0.20, 0.25]`): scored higher than `XGBoost` and `CatBoost` on `NP250` (`0.8758` vs `0.8606` / `0.8333`) by contrasting candidate isomers directly |
| **`FPNet` & `MSCP-FPNet`** | Single-scan vs multi-scan cross-polarity fingerprint prediction | `MSCP-FPNet` alone (`0.5866` `Bench V2`) trailed `FPNet` (`0.6908`) | Blending both beat `FPNet` on every slice (`0.6741 -> 0.6959` on `50/50` gate), showing cross-polarity attention extracts non-redundant signal |
| **`DreaMS`** | Self-supervised spectral transformer pretrained on `201M` spectra for instrument-invariant embeddings | Used as `top-24` Tanimoto analogue propagation feature inside Stage 2 | Required strict `bfloat16`/`float32` precision (`float16` overflowed `-1e9` attention masks to `NaN`s) |
| **`Spec2Mol`** | Pretrained spectrum-to-molecule transformer | **Quarantined (negative validation audit)** | Auditing revealed `93.83%` of `ID_Fold0` molecules had appeared in `Spec2Mol` training (`100%` clean only on `NP250`), so it was excluded from Fold-0 to preserve leak-free evaluation |

Exhaustive 13-contender `Bench V2` scores across every slice are documented in the [Experiment Log](./casmi26_log.html).

---

## 12. Model Selection and Ensemble Evaluation (`Bradley-Terry / ELO`)

When comparing two strong models separated by `0.002–0.005` `MRR@25`, a single dataset average can conceal whether one model consistently wins across molecular subsets or merely got lucky on a handful of Rank-1 flips. To inspect ranking consistency visually during development, we computed pairwise **win rates** and **Bradley-Terry ELO ratings**:

- **How it works**: We draw `300` stratified random `50%` subsamples from the `1,450`-molecule `Bench V2` evaluation set, compare every pair of contenders (`13 * 12 / 2 * 300 = 23,400` pairwise duels) on slice `MRR@25`, and fit a **Bradley-Terry maximum-likelihood model** with bootstrap uncertainty.
- **Bradley-Terry vs. Classic Elo**: Classic Elo updates ratings sequentially after each match (which depends on match order), whereas Bradley-Terry fits one order-invariant global latent strength `S_i` for every model simultaneously so that the predicted probability model `i` beats model `j` is `1 / (1 + 10^((S_j - S_i) / 400))`, then rescales strengths onto an Elo-like scale. Practically, a `+400` point gap corresponds to roughly a `91%` head-to-head slice win rate (`C2_FullSwarm_ICE_GL = 7715.1`, `99.69%` win rate vs `C2_4Fam_MetaBlend = 6355.5`, `68.19%`).

**Three Methodological Caveats**:
1. **Not 300 independent validation trials**: Because all `300` subsamples resample the *same* `1,450` compounds with replacement, the matches are correlated and overlapping. Bootstrap intervals measure **intra-benchmark ranking consistency across subsets**, not independent-sample statistical significance.
2. **Does not prove scaffold generalisation**: High ELO on `Bench V2` simply reflects dominance on `Bench V2`'s slice mixture; it cannot establish how a model behaves on genuinely novel Tier C scaffolds.
3. **Diagnostic, not benchmark evidence**: ELO guides model selection among correlated candidates; final scientific conclusions rest strictly on tier-by-tier `MRR@25` and external submissions.

---

## 13. Results, Generalisation, Negative Results, and External Kaggle Reality

Figure 6 places our three primary evaluation regimes side by side, highlighting why internal gains must never be extrapolated blindly to external competition scores:

![Three Non-Equivalent Evaluation Regimes: Bench V1, Bench V2, and External Public LB](./assets/casmi26_fig6_offline_vs_lb_and_benchmarks.png)

### Interpreting the Offline vs. External Leaderboard Gap

Why did our honest Cycle 1 baseline score `0.4970` on internal `Bench V1` yet land at **`0.119`** (`Rank 6541 / 6997`) on Kaggle Public LB `v1`? Several hypotheses explain this gap, grounded in direct evidence from our audits:

1. **Retrieval & Catalogue Coverage Gap (Established Sensitivity)**: In `Bench V1`, `95.75%` of Tier B and `85.25%` of Tier C molecules sat inside our `1.13M` curated universe, and `v1` lacked the `105.9M` PubChem fallback. Meanwhile, our training audit showed that industrial screening compounds (`enveda-180`) appear in curated natural-product databases only `0.1%` of the time (`254 / 182,941`), compared with `99.6%` (`249/250`) for `enveda-np-examples`. If the hidden public test set contains a high proportion of uncatalogued screening compounds or novel scaffolds (Tier B/C without curated catalogue coverage), `v1`'s `1.13M` lookup hits a retrieval wall.
2. **Catalogue Priors Inflate Curated Natural-Product Scores (Established)**: When we removed `NP250` molecules from our local index and forced recovery purely from `105.9M` PubChem candidates, prior-free `FPNet` scored **`0.2923`**, jumping to **`0.8891`** (`+0.25` prior) and **`0.9457`** (`+0.50` prior) when PubChem citation weights were added. That boost transfers reliably to well-studied natural products, yet remains a hypothesis rather than a guarantee for low-citation test compounds. Until Kaggle `v2` (`ref=59457362`) returns its hidden score, **`0.9058` represents an internal benchmark with catalogue priors — not a forecast of Public LB**.
3. **Aggregate Metrics Conceal Tier Gaps (Established)**: Even on our improved prior-free `MSCP-FPNet-v2` gate, `ID_Fold0` reaches `0.7554` while unseen-spectrum `NP250` sits at `0.4673` (`0.4729` Head A+C) — a **`0.29` MRR gap** hidden whenever only the composite average is quoted.
4. **Significant Negative Results & Engineering Failures**:
   - *`DreaMS` `float16` overflow*: Running `DreaMS` under `torch.autocast(..., float16)` overflowed its `-1e9` attention mask into `NaN`s, silently corrupting an entire `100,000`-spectrum index until pinned to `bfloat16`/`float32`.
   - *Python 3.13 / RDKit dependency conflict*: `ICEBERG`/`GLACIER` required `rdkit==2025.03.6` while CASMI scoring pinned `rdkit==2026.03.3`, requiring subprocess wheel isolation under `/tmp/ice_site` so scoring hashes never drifted.
   - *Kaggle GPU queue timeout (`v2`)*: While `MSCP-FPNet` achieved a `42.66x` speedup on L4 GPU (`0.343s` vs `14.635s` CPU per `400` molecules), Kaggle `Tesla T4` batch queues stalled past `900s`, forcing an automated fallback to a `1019.9s` CPU kernel (`3,225` PubChem rescues, `0` tracebacks) where `ICEBERG` and `GLACIER` had to be disabled (`0/400` coverage).

---

## 14. What We Learned

Separating **established findings** from **open hypotheses** clarifies what this research has actually demonstrated:

### Established Findings
- **Validation hygiene matters more than model complexity**: Fixing `1.606%` tautomer drift (`RDKit 2026.03.3`), stripping `+0.2492` catalogue-flag shortcuts, and quarantining `93.83%` `Spec2Mol` overlap prevented false offline optimism.
- **Conventional spectral matching fails completely outside Tier A**: `Spectral Entropy` achieves `0.8620` on known spectra (`Tier A`), yet scores `0.0000` whenever a molecule lacks reference scans (`Tiers B & C`).
- **Candidate retrieval sets an absolute ceiling**: Expanding retrieval to `710,701` curated structures plus `105.9M` PubChem achieved `99.93%` recall (`1,449 / 1,450`) on `Bench V2` and supplied `3,225` rescues on Kaggle `v2`.
- **Fingerprints and spectral matching provide complementary evidence**: Predicted `10,226`-bit fingerprints plus listwise GBDT rankers lifted zero-spectra Tiers B & C from `0.0000` to `0.3689` / `0.4047` (`0.4970` `Bench V1` composite).
- **Multi-scan cross-polarity attention and hard-isomer contrastive mining help even when trailing solo**: `MSCP-FPNet-v2` (`0.6114`) trailed `FPNet` (`0.6741`) alone, yet improved the zero-leak ensemble across every slice (`0.6741 -> 0.6959`), with `K=16` same-formula negative mining contributing `+0.0331`.
- **All-adduct forward simulation resolves exact-mass isomers**: `GLACIER` (`99.9%` coverage, `+0.0219`) outperformed proton-only `ICEBERG` (`50.2%` coverage, `+0.0047`), pushing `Bench V2` to `0.90582` when paired with `IsoDiff-Net` and listwise `GBDT`s.

### Open Hypotheses & Unresolved Limitations
- **Genuine Tier C unknowns outside `PubChem`**: Neither a `710k` local pool nor `105.9M` PubChem structures can rescue an uncatalogued metabolite missing from Stage 1 retrieval.
- **Public test distribution**: Whether `Kaggle v2`'s `PubChem` rescue + `MSCP-FPNet` + `DreaMS` + `4-Fam MetaRankers` closes the `0.119` gap without forward simulators remains an open test pending external scoring.
- **Stereoisomers and symmetric glycoside regioisomers**: 1D `MS/MS` peak masses carry weak contrast when identical sugar rings attach to symmetric phenolic sites.
- **Next Scientifically Meaningful Experiments**: (1) Evaluate `Kaggle v2` external score and isolate how much comes from `PubChem` recall vs neural ranking; (2) Distill `GLACIER` into a fast CPU-compatible reranker over top-12 candidates so forward physics survives GPU queue timeouts; (3) Train `FragCross-Net` (peak-to-graph cross-attention) and formula-constrained *de novo* graph editors for uncatalogued Tier C molecules.

---

## 15. Reproducibility and Supplementary Material

- **Implementation Notes (`MSCP-FPNet` & Environment)**: `MSCP-FPNet` (`42,606,271` parameters, `85.3 MB` full-data checkpoint) trains in `bfloat16` (`840.1s` on NVIDIA L4 across `274,178` canonical molecules / `2,539,303` filtered scans, reaching `77.61%` top-1 fingerprint accuracy and `79.20%` contrastive accuracy). `DreaMS` runs strictly in `bfloat16` (GPU) or `float32` (CPU) to prevent `float16` attention overflow; `ICEBERG` and `GLACIER` run via isolated Python 3.13 wheel environments (`/tmp/ice_site`, `rdkit==2025.03.6`) while canonical scoring uses `rdkit==2026.03.3`.
- **Experiment Log**: Complete cycle-by-cycle tables, all 13 `Bench V2` contenders, `Bench V1` ledgers, Cycle 3 ablation tables, hyperparameters, debugging history, and compute benchmarks are archived in the [CASMI 2026 Experiment Log](./casmi26_log.html) ([Markdown](./casmi26_experiment_log.md)).
- **Live Telemetry Dashboard**: Worker status, event logs, interactive Pareto frontiers, ELO duels, residual error pockets, and submission status live on the [CASMI 2026 Live Dashboard](./casmi26_live.html).
