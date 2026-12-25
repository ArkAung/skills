# Enveda CASMI 2026: Identifying Unknown Natural Products from Tandem Mass Spectra

*For full cycle-by-cycle ablation tables, hyperparameters, debugging logs, and L4 GPU vs CPU cost benchmarks, read the [CASMI 2026 Experiment Log](./casmi26_log.html) ([Markdown](./casmi26_experiment_log.md)). For live model weights, ELO duels, and submission telemetry, open the [CASMI 2026 Live Dashboard](./casmi26_live.html).*

## 1. The Blind Chemical Identification Problem

Suppose an extract from a medicinal plant produces a promising biological signal, and a high-resolution mass spectrometer isolates a single unknown compound weighing 676.2367 Daltons with elemental formula `C33H40O15`. Knowing the formula alone does not tell a chemist which molecule sits in the vial. Hundreds or thousands of chemically valid molecules share the exact same atomic formula, differ only in how atoms are wired together (constitutional isomers) or oriented in three dimensions, and exhibit completely different pharmacology.

This structural elucidation bottleneck sits at the heart of the [Enveda CASMI 2026 Kaggle competition](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra). Given only experimental tandem mass spectrometry (`MS/MS`) scans and precursor properties for an unknown small molecule, a predictive system must return an ordered list of up to 25 candidate Simplified Molecular Input Line Entry System (`SMILES`) strings ranked by probability. Unlike standard supervised classification where every test label appears cleanly in training, metabolomics and natural-product discovery face three incompatible identification regimes mixed together in unknown proportions: compounds whose reference spectra already exist, known chemical structures that have never had a reference MS/MS scan recorded before, and genuinely novel molecular scaffolds missing from spectral libraries altogether.

Over four iterative research cycles spanning 2,539,608 training scans (82,889,678 peaks) across 274,198 canonical molecules, I learned that high validation scores in CASMI can collapse badly on hidden screening spectra unless validation, feature design, and neural architectures explicitly respect both fragmentation physics and database leakage.

## 2. What Tandem Mass Spectrometry Actually Measures

If you cannot inspect a molecule directly with a camera, the next best physical measurement is to break it apart in a vacuum and weigh the surviving pieces. Liquid chromatography tandem mass spectrometry (`LC-MS/MS`) turns one neutral molecule into an interpretable barcode through four sequential steps:

1. **Ionisation and Adduct Formation**: Inside the source, the neutral molecule (`M`) picks up or loses a small charged species rather than flying bare. In positive ionisation mode it commonly binds a proton (`[M+H]+`, adding `+1.0073 Da`) or sodium ion (`[M+Na]+`, adding `+22.9892 Da`). In negative mode it loses a proton (`[M-H]-`) or pairs with formate from the solvent (`[M+CH2O2-H]-`, adding `+44.9982 Da`). Because two scans of the same compound under different adducts start from shifted precursor mass-to-charge ratios (`m/z`), any pipeline that compares spectra directly without first removing the adduct mass shift fails across modes.
2. **Precursor Isolation**: A quadrupole filter and, on trapped ion mobility time-of-flight (`timsTOF`) instruments, an ion mobility stage isolate ions matching one narrow precursor `m/z` window before fragmentation begins.
3. **Collision-Induced Dissociation (Collision Energy)**: Selected precursor ions pass through neutral nitrogen or argon gas inside a collision cell. Raising the collision energy (`eV`) transfers greater vibrational energy into bonds: low voltages (10 to 20 eV) snap labile outer linkages such as sugar-oxygen glycosidic bonds first, whereas high voltages (50 to 80 eV) shatter the harder heterocyclic rings inside the core scaffold.
4. **Fragment Detection**: A detector records each charged daughter fragment's `m/z` and normalised relative intensity.

![How Tandem Mass Spectrometry Turns One Molecule into Complementary Fragment Signatures](./assets/casmi26_fig1_msms_and_real_spectrum.png)

The teaching example above shows real scans recorded in the training dataset for the flavonoid glycoside `TZJALUIVHRYQQB` (`C33H40O15`, neutral mass `676.2367 Da`, represented across 12 scans). Notice how physically legible the fragmentation cascade becomes even to a newcomer:

- In positive `[M+H]+` mode at **20 eV** (bottom left), the intact protonated precursor survives at `m/z 677.24` (`10.3%` relative intensity), the base peak (`100%`) appears at `m/z 531.19` after losing exactly `146.06 Da` (one deoxyhexose / rhamnose sugar ring), and losing a further `162.05 Da` (one hexose / glucose sugar ring) leaves the core aglycone at `m/z 369.13` (`25.0%`). Every major gap corresponds to a real chemical bond cleavage.
- Pushing the exact same ion to **60 eV** (bottom right, upper trace) drives secondary cleavage into the prenyl substituent (`-C4H8`, leaving `m/z 313.07` at `100%`), whereas negative-mode formate adduct fragmentation at **50 eV** (`[M+CH2O2-H]-`, lower mirror trace) exposes complementary deprotonated sugar-loss (`513.18`) and aglycone (`367.12`) ions.

That multi-scan complementarity carries directly over to evaluation. Across the 400 unseen public test compounds (`1,213` spectra total), each molecule provides between 1 and 9 scans (median `3`), spanning `987` positive scans (`959` `[M+H]+`, `22` `[M+Na]+`) and `226` negative scans (`193` `[M-H]-`, `31` `[M+CH2O2-H]-`). Models that inspect only a single scan discard cross-polarity and cross-energy constraints sitting in the same molecular query.

## 3. Three Identification Regimes and Three Real Leakage Traps

Before training any ranker, an exploratory audit revealed why a single cross-validation (`CV`) number hides almost everything important in CASMI. A realistic test batch blends three fundamentally distinct identification difficulties:

- **Tier A (Known Reference Spectra)**: At least one experimental MS/MS spectrum of the target molecule already sits in the training library, recorded under another collision energy, instrument (`Orbitrap` vs `timsTOF`), or adduct. Here direct spectral matching excels because experimental fragmentation motifs mostly repeat.
- **Tier B (Known Structure, Zero Reference Spectra)**: The molecule's 2D graph sits inside large chemical catalogues such as [PubChem](https://pubchem.ncbi.nlm.nih.gov/) or natural-product repositories, yet zero reference spectra exist for it in the training library. Direct spectral lookup scores zero (`0.0000` in my initial baseline); a model must bridge experimental peaks to candidate graphs either by predicting molecular substructures from spectra or by simulating spectra from candidate graphs.
- **Tier C (Unseen Molecular Scaffold)**: Neither reference spectra nor closely analogous training scaffolds exist. Generalisation relies on physical fragmentation grammar, conserved neutral-loss chemistry, elemental composition bounds, and out-of-distribution structural reasoning.

![Three Validation Regimes and Three Leakage Traps](./assets/casmi26_fig2_three_tiers_and_leakage.png)

While building splits to mirror Tiers A, B, and C, I uncovered three severe leakage hazards that would otherwise make offline scores look far better than external test performance:

1. **Tautomer Key Drift Under Pinned RDKit (`1.61%` Silent Leak)**: Molecules such as keto-enol or imine-amine heterocycles can be drawn in multiple valid tautomeric SMILES that convert to identical connectivity keys under the competition's scoring standard. Running the pinned [RDKit](https://www.rdkit.org/) `2026.03.3` tautomer canonicaliser showed that `4,459` of `277,566` unique training SMILES (`1.606%`) switch the 14-character connectivity layer of the International Chemical Identifier key (`InChIKey14`) relative to the raw training column. Splitting folds by raw string instead of canonical `metric_key` leaks identical underlying molecules across train and validation. In addition, inferring inside an older RDKit build silently mismatches canonical keys at test time; I packaged the exact `2026.03.3` wheel into Kaggle kernels so training, validation, and submission agree identically.
2. **Catalogue Popularity Bias (`+0.249` Fake Validation Jump)**: Examining data provenance showed that `99.6%` of `enveda-np-examples` compounds appear in curated natural-product databases, compared with only `0.1%` of `enveda-180` screening compounds. When I tested adding just four catalogue-membership metadata flags in Cycle 1, internal zero-spectra CV leapt from `0.4970` to `0.7462` (`+0.2492`). That gain came mostly from teaching tree rankers to pick famous catalogue molecules by provenance metadata whenever spectra were ambiguous, instead of reading fragment peaks. When I later stripped priors out for an honest first Kaggle probe (`v1`), Public Leaderboard (`LB`) landed at `0.119`.
3. **Pretrained Foundation Model Overlap (`Spec2Mol` Audit)**: Publicly pretrained spectral models often train on MassBank, Global Natural Products Social Molecular Networking (`GNPS`), or National Institute of Standards and Technology (`NIST`) mixtures that overlap competition folds. When I audited held-out molecules against [Spec2Mol](https://github.com/KavrakiLab/Spec2Mol) training coverage, `100.0%` (`250/250`) of `Slice_NP250_FoldSafe` molecules were clean, whereas only `6.17%` (`74/1,200`) of Fold-0 in-distribution (`ID`) molecules and `5.79%` (`56/967`) of low-citation molecules were unseen (`93.83%` had already appeared during pretraining). Excluding `Spec2Mol` from Fold-0 evaluation prevented false optimism.

## 4. End-to-End Architecture and the `MRR@25` Scoring Rule

Every candidate identification pipeline in CASMI separates into three sequential stages with strict error bounds:

![System Pipeline and MRR@25 Scoring Rule](./assets/casmi26_fig3_pipeline_architecture.png)

**Stage 0 (Query Pooling and Precursor Repair)**: All scans belonging to one test compound are grouped together, neutral precursor masses are derived using validated adduct offsets, and anomalous precursor errors (`51,295` scans or `2.02%` exceeded `50` parts per million (`ppm`) mass error in training, alongside `27,789` adduct string corrections) are repaired or flagged before retrieval.

**Stage 1 (Candidate Retrieval)**: Because brute-force neural scoring over `100M+` molecules per query would time out, candidate generation slices a neutral monoisotopic mass window (`+-10 ppm`, capturing instrument mass uncertainty) out of a pre-indexed `710,701`-molecule unified pool built from training structures, public MS/MS references, and natural-product catalogues. For each molecule, up to `160` retained candidates form the Stage 1 candidate slate. On internal validation `Bench-V2` (`1,450` molecules), this Stage 1 pool captures `1,449 / 1,450` true answers (`99.93%` recall ceiling), while a second memory-mapped tier over `105.9M` PubChem structures supplies fallback candidates whenever a screening query misses the unified pool (`3,225` PubChem rescues injected during Kaggle `v2` inference over the `400` public test queries). Notice the mathematical constraint: **no ranker in Stage 3 can recover a molecule missing from Stage 1**.

**Stage 2 (Multi-Modal Scoring Channels)**: Every `(query, candidate)` pair inside the slate receives heterogeneous evidence signals spanning four complementary paradigms: library spectral matching (`Spectral Entropy`, `Modified Cosine`, [`DreaMS`](https://github.com/pluskal-lab/DreaMS)), molecular fingerprint predictors (`FPNet`, `MSCP-FPNet`), forward fragmentation simulators ([`GLACIER`](https://arxiv.org/html/2606.29161v1), [`ICEBERG`](https://iceberg-ms.mit.edu/)), and physical/elemental features (mass ppm error, double-bond equivalents, neutral-loss counts, formula match).

**Stage 3 (Listwise Meta-Ranking and Top-25 Deduplication)**: Listwise gradient-boosted decision tree (`GBDT`) rankers (`LightGBM`, `CatBoost`, `XGBoost`) and `IsoDiff-Net` (a set-transformer listwise ranker applying self-attention across all competing candidates in one query's slate so exact-mass isomers are compared relative to each other) combine Stage 2 scores per candidate pool, apply an explicit Rank-1 lock guard when direct library cosine confirmation exceeds `0.96` with a `>= 0.08` margin, and deduplicate output predictions by canonical `InChIKey14` into 25 slots.

All 25 slots are evaluated by **Mean Reciprocal Rank at 25 (`MRR@25`)**. If the true `InChIKey14` lands at rank `r` between 1 and 25, that molecule scores `1 / r`; if it misses the top 25, it scores `0.00`:

- Rank 1 earns `1.00`, Rank 2 earns `0.50`, Rank 3 earns `0.33`, Rank 5 earns `0.20`, Rank 10 earns `0.10`, Rank 25 earns `0.04`, and Rank 26+ earns `0.00`.

Dropping just one slot from Rank 1 to Rank 2 sacrifices `0.50` MRR points, equal to fixing twelve rank-25 rescues combined. Fine-grained discrimination among chemically plausible exact-mass isomers therefore matters far more for top leaderboard gains than weak heuristics.

## 5. Multi-Modal Scoring: Why Fingerprints, Embeddings, and Multi-Scan Attention Diverge

Before comparing architectures, it helps to see why two broad scoring families provide fundamentally different evidence:

- **Direct Spectral Similarity (`Modified Cosine` and `Spectral Entropy`)**: Compares fragment peak `m/z` values and intensities directly between the unknown query scan and stored reference spectra. It is fast and accurate (`0.8620` MRR@25, `97.25%` Recall@25 on `Tier A` in Cycle 0) whenever the molecule has a reference scan in the library, yet scores `0.0000` on `Tier B` and `Tier C` where zero reference scans exist (`0.2155` overall `Bench V1` composite).
- **Molecular Fingerprints (`10,226` Structural Bits)**: Instead of expecting a prior reference scan, a fingerprint neural network translates experimental MS/MS peaks into a binary vector indicating which local chemical motifs (rings, functional groups, circular `Morgan` atom neighborhoods, and `MACCS` structural keys) appear in the unknown structure. Every candidate molecule in the retrieved pool already has an exact computed fingerprint vector, allowing zero-spectra matching across novel `Tier B` and `Tier C` candidates. Moving from spectral lookup to gradient-boosted rankers armed with analogue voting, neutral-loss rules, and predicted fingerprints lifted `Tier B` (`0.0000 -> 0.3689`) and `Tier C` (`0.0000 -> 0.4047`), raising `Bench V1` prior-free MetaBlend to `0.4970` (`82.17%` Recall@25).

To climb higher on novel structures without leaning on catalogue-popularity cheats, Stage 2 needs three genuinely orthogonal neural views of how peaks map onto molecular graphs:

- **Spectral Embeddings ([`DreaMS`](https://github.com/pluskal-lab/DreaMS))**: A self-supervised transformer pretrained across 201 million MS/MS spectra learns 1,024-dimensional embeddings capturing biochemical neighborhood similarity even when peak ratios shift across instruments. Crucially, `DreaMS` must remain in `bfloat16`/`float32` precision during inference; early tests under `float16` overflowed peak attention projections into `NaN` values until cast cleanly to `bf16`/`fp32`.
- **Single-Polarity Fingerprint Networks (`FPNet`)**: Supervised encoders predict the `10,226`-bit structural vector per single scan and average predictions across scans afterward, missing interactions between opposite polarities or stepped energies.
- **Multi-Scan Cross-Polarity Network (`MSCP-FPNet`)**: Because compounds such as `TZJALUIVHRYQQB` pair positive glycoside cleavages with negative-mode aglycone fragments, I designed `MSCP-FPNet` to ingest up to 8 scans per molecule simultaneously:

![MSCP-FPNet Conceptual Flow and Hard-Isomer Gate Progression](./assets/casmi26_fig4_mscp_architecture.png)

Inside `MSCP-FPNet`, continuous `m/z` positions and precursor neutral losses pass through multi-scale Fourier encodings conditioned on ionisation polarity, adduct type, and collision energy. Intra-scan transformer layers extract local fragmentation motifs inside each scan, and cross-scan attention pools positive and negative fragments together before branching into three heads:
1. **Head A (`10,226`-bit Fingerprint Logits)** predicting fine structural keys for candidate filtering.
2. **Head B (Elemental Vector)** regressing core atom counts (`C, H, N, O, P, S`, halogens) to penalise mismatched formulas.
3. **Head C (256-d Isomer Bi-Encoder)** learning a joint contrastive space between multi-scan spectra and molecular graphs.

In Cycle 3, I tested whether random in-batch negatives limit Head C's resolution. Random pairs differ heavily in molecular mass and heteroatom counts, so a contrastive encoder can separate them without examining subtle fragment intensity differences. Replacing random negatives with online mining over `K = 16` **same-formula hard decoys** forced `MSCP-FPNet-v2` to separate constitutional isomers sharing exact mass and elemental formula.

Because `Bench-V2` weights slices as `0.40 * ID_Fold0 + 0.45 * NP250_FoldSafe + 0.15 * LowCit_Novel`, whereas my Cycle 3 orthogonality gate evaluates strictly on a balanced `50/50 Composite` (`0.50 * ID_Fold0 + 0.50 * NP250_FoldSafe`) giving the 250 fold-safe natural products half of the total weight, the baseline `FPNet_fold0` score reads `0.6908` under `Bench-V2` weighting and `0.6741` on the balanced `50/50` gate. Measured directly on that zero-leak `50/50` gate:

- Hard-formula negative mining boosted standalone `MSCP-FPNet` by `+0.0331` (`0.5783 -> 0.6114`), improving both `NP250` (`0.4346 -> 0.4673` / `0.4729`) and `ID_Fold0` (`0.7219 -> 0.7554`).
- Blending `MSCP-FPNet-v2` with single-polarity `FPNet` raised the zero-leak neural ensemble from `0.6741` (`FPNet` alone) and `0.6871` (`FPNet + C2 MSCP`) up to `0.6959` (`71.75%` Top-1 on Fold-0, `40.40%` on NP250) on the 50/50 gate and **`0.7099`** (`66.00%` Top-1 across all 1,450 queries, `0.8849` on `timsTOF`) inside Cycle 3 validation. Scaled across `274,178` canonical training molecules (`2,539,303` scans in `840.1s` on an L4 GPU), full training reached `77.61%` top-1 fingerprint accuracy and `79.20%` contrastive isomer accuracy.
- Adding a permutation-equivariant peak-to-candidate attention refiner (`FragCross-Net`, scoring the top-64 isomers jointly with zero positional order bias) cleared the FoldSafe orthogonality gate (`0.6956 -> 0.6981`, `+0.0025`, raising `ID_Fold0` from `0.8165` to `0.8224` and `Top-1` to `72.92%` with `1,444 / 1,450` top-64 recall). Inside the full Cycle 3 swarm on `Bench-V2`, prior-free LightGBM jumped `+0.0209` (`0.7490 -> 0.7699`, `NP250 = 0.6463`), and paired forward physics reached **`0.9056`** Composite MRR@25 (`0.9449` on `timsTOF`, `84.90%` Top-1 accuracy across all `1,450` molecules). Because Kaggle `v2` later exposed an offline oracle-mass discrepancy, Cycle 3.5 re-trains and re-evaluates these models purely on raw measured precursor masses.

## 6. Separating Exact-Mass Isomers With Forward Physical Simulators

Why do inverse fingerprint models still struggle on closely related constitutional isomers, even with multi-scan attention? Consider two real `C11H12N4O3S` isomers from the training set (shown below, bottom left): `VLYWMPOKSSWJAL` (`[M+H]+ 281.0703`) and `FXHCNYQRORUGQO` (`[M+H]+ 281.0704`). Both share the exact same elemental formula, nearly identical precursor mass (`0.0001 Da` apart, far tighter than instrument resolution), and overlapping heteroaromatic ring bits. Yet under fragmentation, `VLYWMPOKSSWJAL` produces `m/z 126.07`, `156.01`, and `124.09`, while `FXHCNYQRORUGQO` cleaves at `m/z 139.00`, `123.06`, and `97.08`, yielding a fragment cosine similarity of just `0.0399`.

Compressing a rich MS/MS spectrum into bit probabilities loses bond-cleavage specificity. **Forward physical simulators** reverse the modelling direction:

![Forward Spectral Prediction and Exact-Mass Isomer Separation](./assets/casmi26_fig5_forward_simulation.png)

Rather than predicting molecular bits from peaks, a forward simulator accepts each candidate's explicit 2D chemical graph plus query conditions (adduct type and collision energy) and predicts the synthetic fragmentation spectrum that structure would generate inside the collision cell. Measuring direct spectral similarity between each simulated candidate spectrum and the true experimental scan separates isomers whose bulk substructure bits look nearly indistinguishable.

Integrating two neural fragmentation predictors from the [ms-pred](https://github.com/coleygroup/ms-pred) ecosystem inside an isolated Python 3.13 L4 environment tested forward simulation across `1,226` multi-isomer query molecules eligible for simulator reranking within the `1,450`-molecule `Bench-V2` evaluation:

- **[ICEBERG](https://iceberg-ms.mit.edu/) (Two-Stage Fragment Graph Predictor)**: Enumerates bond disconnections and hydrogen transfers before scoring peak intensities (`4.86 GB` GPU memory (`VRAM`), `51.7 pred/s`). ICEBERG boosted protonated queries cleanly (`Composite 0.8804 -> 0.8851`, raising `ID_Fold0_timsTOF` `0.9229 -> 0.9346`). Because ICEBERG supports `[M+H]+` adducts only, however, it covered just `616 / 1,226` (`50.2%`) of multi-isomer molecules and left `Slice_NP250_FoldSafe` unchanged (`0.8794 -> 0.8794`) where formate, sodium, and negative ions dominated.
- **[GLACIER](https://arxiv.org/html/2606.29161v1) (Single-Pass Object-Detection Frag Predictor)**: Predicts multi-breakpoint cleavage across all major ionisation modes and adducts in a single pass (`117.3 pred/s`), reaching `1,225 / 1,226` (`99.9%`) coverage and lifting `Bench-V2` MetaBlend by `+0.0219` (`0.8804 -> 0.9023`), including `+0.0268` on `NP250` (`0.8794 -> 0.9062`).
- **Combined Physical Alignment (`ICEBERG + GLACIER`)**: Pairing both complementary simulators atop the 4-family listwise ranker plus Rank-1 library lock (`cosine >= 0.96`, margin `>= 0.08`) pushed `Bench-V2` to **`0.9058` Composite MRR@25** (`84.48%` Rank-1 exact hit accuracy, `ID_Fold0 = 0.9017`, `timsTOF = 0.9393`, `NP250 = 0.9083`, `LowCit = 0.9094`).

## 7. Non-Comparable Benchmarks, External Kaggle Reality, and Honest Caveats

Plotting validation scores from different cycles onto one continuous curve implies apples-to-apples progress when underlying molecule pools and feature policies changed fundamentally. In CASMI, internal benchmarks evolved deliberately across cycles as leak audits closed loopholes, creating four non-equivalent evaluation regimes:

![Three Non-Equivalent Evaluation Regimes: Bench V1, Bench V2, and External Public LB](./assets/casmi26_fig6_offline_vs_lb_and_benchmarks.png)

| Evaluation Regime | Molecules / Source | Candidate Pool Size | Prior / Leakage Policy | Best Honest Score | What It Actually Proves |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Internal Bench V1** (`C0` - `C1`) | `2,000` (`400` Tier A / `1,200` B / `400` C) | `1,130,944` unified catalog | Synthetic zero-spec split; `95.75%` Tier B / `85.25%` Tier C pool recall | `0.4970` prior-free (`0.7462` rejected w/ priors) | Value of supervised fingerprints (`0.2155 -> 0.4970`) and catalogue leakage trap (`+0.249`) |
| **Internal Bench V2** (`C2`) | `1,450` (`1,200` Fold-0 ID + `250` FoldSafe NP) | `710,701` pool + `105.9M` PubChem (`99.93%` recall) | Strict `metric_key` fold hygiene; `Spec2Mol` excluded from Fold-0 | `0.7490` prior-free (`0.9058` swarm w/ GL+ICE+priors) | Orthogonality of 4 rankers + all-adduct forward physics (`+0.0254` from ICE+GL) |
| **External Kaggle Public LB `v1`** | `400` blind test (`1,213` scans) | `1.13M` CPU pool (no PubChem Channel B) | Zero catalogue priors; prior-free `v1` baseline | **`0.119`** (Rank `6541 / 6997`) | Reality check: public test behaves largely like uncatalogued / novel Tier B-C queries |
| **External Kaggle Public LB `v2`** | `400` blind test (`1,213` scans) | `710k` pool + `105.9M` PubChem (`3,225` hits) | CPU fallback (`1019.9s`, T4 GPU queued >900s; `0/400` ICE/GL) | **`0.204`** (Rank `5679 / 7004`) | `+0.085` (`+862` ranks) over `v1`; exposed `10.94x` logit scale mismatch and CPU simulator gap |
| **Internal Bench-V2 Real-Mass** (`C3.5`) | `1,448` (`1.172 ppm` median real `timsTOF` mass) | `710,701` pool + `105.9M` PubChem (`98.83%` recall) | Calibrated `z`-scores, real `precursor_mz`, dual-view `FPNet`, `FragCross-Net` | `0.7897` prior-free (`0.9280` guarded swarm) | `88.12%` Top-1 (`0.9651` `timsTOF`) with `abs_ppm` leak dropped `4.50% -> 0.28%` |
| **External Kaggle Public LB `v3`** | `400` blind test (`1,213` scans) | `710k` pool + `105.9M` PubChem (`3,225` hits) | T4 GPU (`839.4s`); calibrated `z`-scores, `MSCP-v2`, `FragCross-Net`, `ICE/GL 164/400` | **`0.250`** (Rank `5785 / 7318`) | **`+0.046` (`+22.5%`) over `v2`**, **`+0.131` (`+110.1%`) over `v1`**; `+246` ranks at scoring |

Four scientific caveats and negative results govern how these numbers should be interpreted:

1. **Catalogue Priors and the `v2` Autopsy**: When I stripped `NP250` molecules out of our local index and forced recovery purely from the `105.9M` PubChem tier, prior-free `FPNet` scored `0.2923`, jumping to `0.9234` (`+0.35` prior) and `0.9506` (`+0.60` prior) under Cycle 3.5 unified scoring. That boost holds reliably on well-studied natural products (`99.6%` catalogue presence), yet provides much less help on obscure screening molecules (`0.1%` catalogue coverage). When external Kaggle `v2` returned **`0.204`** (Rank `5679 / 7004`), auditing the scored predictions revealed why it trailed offline `0.8804`: a `10.94x` logit scale mismatch (`z_std = 1.708` in training vs `18.686` and `0.082` at inference) let unranked PubChem Kekule structures overwrite Rank #1 on `30 / 400` (`7.5%`) queries, while offline `Bench-V2` leaked `0.000000 ppm` oracle precursor masses (`4.50%` tree gain) and CPU fallback dropped `ICEBERG`/`GLACIER` to `0/400`.
2. **Bradley-Terry ELO Ranking Methodological Caveat**: To compare ranker stability visually in telemetry, we fitted Bradley-Terry ELO ratings across `300` stratified bootstrap subsamples drawn from `Bench-V2` (`C2_FullSwarm_ICE_GL = 7715.1`, `99.69%` pairwise win rate vs `C2_4Fam_MetaBlend = 6355.5`, `68.19%`). Because those `300` subsamples resample the same `1,450` compounds with replacement, ELO scores quantify **intra-benchmark ranking consistency across subsets**, rather than 300 independent validation trials. Complete model duel tables sit in the [Experiment Log](./casmi26_log.html).
3. **GPU Speedup vs Kaggle Queue Constraints**: On isolated 400-molecule microbenchmarks, `MSCP-FPNet` ran in `0.343s` on an L4 GPU (`0.00026` Compute Units per 400 molecules at `2.73 CU/hr`) compared with `14.635s` on CPU (`42.66x` GPU speedup). In practice, Kaggle `Tesla T4` kernel queues blocked past 900 seconds during `v2` deployment, forcing an automated fallback to a CPU kernel (`1019.9s`, `3,225` PubChem rescues, active `RDKit 2026.03.3`, zero tracebacks) where `ICEBERG` and `GLACIER` had to be disabled (`0/400` coverage) to meet inference time limits. For `v3`, the `Tesla T4` GPU kernel cleared the queue in `20s`, ran `ICEBERG` (`42.2 pred/s`) and `GLACIER` (`90.46 pred/s`) across all `164 / 400` covered multi-isomer queries in `839.4s`, and pushed Public LB to **`0.250`**.
4. **Aggregate Metrics Conceal Tier Gaps**: Even on our improved prior-free `MSCP-FPNet-v2` gate, `ID_Fold0` sits at `0.7554` while unseen-spectrum `NP250` sits at `0.4673` (`0.4729` Head A+C) - nearly a `0.29` gap disguised if only the composite number is quoted.

## 8. The `v2` Autopsy, Cycle 3.5 Real-Mass Rebuild, and `v3 = 0.250`

![Cycle 3.5 Real-Mass Leak-Free Evolution](./assets/casmi26_c35_evolution.png)

Instead of chasing higher offline numbers on an optimistic benchmark, I rebuilt the Cycle 3.5 pipeline around the four failure modes exposed by Kaggle `v2`:

- **Calibrated Neural Logits and Dual-View `FPNet`**: Every neural backbone now emits within-query `z`-scores calibrated on fold-safe validation splits rather than raw dot products (`fp_ll_gap` now carries `61.6%` of LightGBM split gain), and `FPNet` averages single-scan and merged-spectrum views (`0.68411` calibrated composite, `0.69204` paired with `MSCP-v2`).
- **Real `timsTOF` Mass Error (`1.172 ppm` Median)**: Replacing oracle pool masses with measured `precursor_mz` (`1.172 ppm` median, `3.685 ppm` p95, `21 / 1,450 > 10 ppm`) collapsed `abs_ppm` tree gain from `4.50%` down to `0.28%`, proving the ranker no longer leans on exact-mass leakage.
- **Shifted-Peak Analogs, `FragCross-Net`, and `v3` GPU Deployment**: Adding `+/- 150 Da` modified-cosine analog propagation (`2.43%` gain, `0.37758` standalone) and training `FragCross-Net` (`0.6459` Top-1 gate) pushed the 4-family prior-free blend to **`0.78967`** (`+0.0407` over Cycle 2 prior-free) and **`0.92801`** full guarded swarm (`88.12%` Top-1, `0.96506` `timsTOF`, `0.93579` `NP250`, `0.93541` `LowCit`). Deploying that full stack on Kaggle `Tesla T4` (`839.4s`, `164 / 400` `ICEBERG + GLACIER`, `3,225` PubChem hits) lifted external Public LB from `0.204` to **`0.250`** (**Rank `5785 / 7318`**, **`+246` ranks** at scoring and **`+110.1%`** over `v1`).

## 9. What Remains Unsolved and Next Steps

Three structural barriers still limit automatic molecular elucidation from spectra alone:

- **Novel Molecules Absent from Retrieved Pools**: Neither a `710,701`-compound local pool nor `105.9M` PubChem structures can rescue a genuinely uncatalogued metabolite (`Tier C`). De novo molecular generation (constrained SMILES or graph generation conditioned on fragment peaks, paired with formula-tree search) is required to propose structures outside lookup indexes.
- **CPU Inference Latency for Heavy Forward Simulators**: Distilling GPU-only physical predictors (`ICEBERG` and `GLACIER`) or tightening candidate rerank budgets (`top-12` instead of `top-48`) is essential whenever Kaggle GPU queues force CPU execution.
- **Fine Stereoisomers and Glycosylation Branch Regioisomers**: One-dimensional MS/MS fragment masses carry weak geometric contrast when identical sugar substituents attach to symmetric phenolic sites on a flavonoid scaffold, driving many residual failures highlighted in our [Live Dashboard](./casmi26_live.html).

## 10. Final Private Leaderboard Closeout

Enveda CASMI 2026 closed on **December 14, 2026 (`23:59 UTC`)** across `7,275` ranked teams on the final Private Leaderboard. Final standings revealed a sharp Public-to-Private shakeup: the `#1` Public LB entry (`0.595`) dropped below the `#1` Private LB winner (`0.509`, `MarvinTMB`).

| Submission | Public LB | Final Private LB | Shakeup Delta | Notes |
| :--- | ---: | ---: | ---: | :--- |
| `v1` (`ref=59426004`) | `0.119` | **`0.093`** | `-0.026` | Zero-leak library + open catalog baseline |
| `v2-cpu` (`ref=59457362`) | `0.204` | **`0.191`** | `-0.013` | 4-family MetaRanker + 105.9M PubChem (CPU fallback) |
| `v3-gpu` (`ref=59794386`) | `0.250` | **`0.235`** | `-0.015` | T4 GPU + `FragCross-Net` + `ICE/GL 164/400` (**Rank `5,762 / 7,275`**) |

Our three submissions held tightly between Public and Private (`-0.013` to `-0.026`), confirming that our leak-free validation discipline avoided public-split overfitting even though `v3` remained capped by logit-scale and library-coverage bugs uncovered in our post-mortem. With CASMI 2026 closed, the evolutionary ML swarm moved immediately to **Kaggle Playground Series S6E12: Predicting Employee Attrition** (`[S6E12 Article](./s6e12.html)` · `[S6E12 Live](./s6e12_live.html)`).

For complete model hyperparameters, cycle-by-cycle ablation tables across all contenders, residual error breakdowns, and compute cost logs, continue to the [CASMI 2026 Experiment Log](./casmi26_log.html). For archived worker telemetry, submission history, and Pareto/ELO drill-downs, visit the [CASMI 2026 Live Dashboard](./casmi26_live.html).
