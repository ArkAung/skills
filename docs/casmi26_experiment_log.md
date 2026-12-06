# Enveda CASMI 2026: Complete Experiment Log, Benchmarks, and Telemetry Reference

*Companion log to the [CASMI 2026 Research Article](./casmi26.html) ([Markdown](./casmi26_blog.md)) and the [CASMI 2026 Live Dashboard](./casmi26_live.html).*

## 1. Dataset and Pre-Processing Audit

Exploratory audit across `train.parquet`, `test.parquet`, and provenance tables under [RDKit](https://www.rdkit.org/) `2026.03.3`:

| Metric / Split Property | Verified Count or Value | Engineering Notes |
| :--- | :--- | :--- |
| Training MS/MS rows (`train.parquet`) | `2,539,608` | `82,889,678` total fragment peaks logged in Cycle 0 |
| Unique raw SMILES strings | `277,566` | Collapse to `274,198` canonical `metric_key` keys under RDKit `2026.03.3` |
| Tautomer key drift (`inchikey14` mismatch) | `4,459` (`1.606%`) | Prevented silent fold leakage via canonical tautomer `metric_key` grouping |
| Adduct normalization fixes | `27,789` | Normalized `adduct` labels prior to neutral-mass calculation |
| Precursor error `> 50 ppm` scans | `51,295` (`2.02%`) | Flagged in Stage 0 repair prior to `+-10 ppm` pool lookup |
| Native `timsTOF` training scans | `1,154,969` | `1,153,785` from `enveda-180` + `1,184` from `enveda-np-examples` |
| Curated NP catalogue presence bias | `99.6%` vs `0.1%` | `99.6%` of `enveda-np-examples` vs `0.1%` of `enveda-180` sit in curated NP databases |
| Public `test.parquet` queries | `1,213` spectra (`400` mols) | Scans/mol: `min=1`, `p50=3`, `max=9`; `987` pos (`959 [M+H]+`, `22 [M+Na]+`), `226` neg (`193 [M-H]-`, `31 [M+CH2O2-H]-`) |

![EDA Spectra Landscape and Adduct Audit](./assets/casmi26_eda_spectra_landscape.png)

## 2. Benchmark Definitions, Formulae, and Leakage Audits

Because each benchmark version changed split populations, pool construction, and prior rules, cross-version composites are **not directly comparable**.

| Benchmark | Molecules | Pool & Retrieval Structure | Composite Formula | Purpose & Guardrail |
| :--- | :--- | :--- | :--- | :--- |
| **Bench V1** (`C0` - `C1`) | `2,000` (`400` Tier A / `1,200` Tier B / `400` Tier C) | `1,130,944` unified catalog (`A/B/C` recall `99.75% / 95.75% / 85.25%`) | `0.25*A + 0.55*B + 0.20*C` | Quantify zero-spectra lift and audit catalogue metadata leakage (`+0.249` jump) |
| **Bench V2** (`C2`) | `1,450` (`1,200` `Slice_ID_Fold0` [`600 timsTOF`, `967 LowCit`] + `250` `Slice_NP250_FoldSafe`) | `710,701` pool + `105.9M` PubChem (`top160_pool_recall = 0.99931`, `1,449/1,450`) | `0.40*ID_Fold0 + 0.45*NP250 + 0.15*LowCit` | Evaluate 4-family rankers + all-adduct forward simulators (`ICEBERG`, `GLACIER`) |
| **C3 50/50 Gate** (`C3`) | `1,450` (`ID_Fold0` & `NP250_FoldSafe`, equal slice weight) | Same `710,701` zero-leak fold pools | `0.50*ID_Fold0 + 0.50*NP250_FoldSafe` | Isolate neural fingerprint & hard-isomer contrastive gain without prior or tree rankers |

### Pretrained `Spec2Mol` Overlap Audit (`c3_spec2mol_audit.json`)

- Verdict: **`CLEAN_ON_NP250_LEAKY_ON_FOLD0`**
- `Slice_NP250_FoldSafe`: `250 / 250` (`100.0%`) clean unseen relative to `Spec2Mol` training (`248` matched in `held_out_molecules.csv`).
- `Slice_ID_Fold0`: only `74 / 1,200` (`6.17%`) clean; `1,126 / 1,200` (`93.83%`) already seen during pretraining.
- `Slice_LowCit_Novel`: only `56 / 967` (`5.79%`) clean.
- Policy action: excluded `Spec2Mol` signals from Fold-0 evaluation and kept quarantined exclusively for verified fold-safe scaffolds.

## 3. Cycle 0 and Cycle 1 Quantitative Ledger (`Bench V1`)

**Hyperparameters and Configuration (`Bench V1`)**:
- `C1_MetaBlend_PriorFree` weights (`[LightGBM, CatBoost, XGBoost]`): `[0.6, 0.1, 0.3]` over `47` strictly prior-free features (`method="average"` tie-invariant shared ranks; hard Rank-1 lock disabled at `0.49702` vs `0.49463`).
- `Bench V1` open universe: `1,130,944` canonical keys (`Train`: `274,115`, `COCONUT 2.0`: `436,389`, `PubChemLite CC0`: `385,693`, `ChEBI + LIPID MAPS`: `93,783`), `Morgan2048` + `MACCS` bitvectors.

| Cycle / Contender | Bench A (Known Ref) | Bench B (Zero-Spec) | Bench C (Unseen Scaffold) | Bench V1 Composite | Orthog. vs Lib / Recall@25 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `C0_ModCosine` | `0.78111` (`Top1=0.700`) | `0.00000` | `0.00000` | `0.19528` | Direct baseline |
| `C0_NeutralLoss` | `0.76508` | `0.00000` | `0.00000` | `0.19127` | `orthog=0.3330` |
| `C0_Entropy` (`12.4s`) | `0.86199` (`Top1=0.7975`) | `0.00000` | `0.00000` | `0.21550` | `orthog=0.1845`, `Recall@25=0.9725` |
| `C1_AnalogProp` | - | `0.11253` | `0.17337` | `0.30048` | Neighbour voting baseline |
| `C1_Linear` | - | `0.29555` | - | `0.42278` | Linear pairwise blend |
| `C1_CatBoost` | - | - | - | `0.48809` | Prior-free GBDT |
| `C1_XGB` | - | - | - | `0.49166` | Prior-free GBDT |
| `C1_LGBM` | - | - | - | `0.49364` | Prior-free GBDT |
| `C1_MetaBlend_PriorFree` | `0.85282` | `0.36886` (`B_tims=0.41428`) | `0.40471` | `0.49702` | `Recall@25=82.17%` |
| `C1_WithPriors_Ablation` *(Rejected)* | - | `0.68844` | `0.78617` | `0.74622` | `+0.249` fake CV from 4 catalogue flags |

![Cycle 0 and Cycle 1 Tier Archaeology](./assets/casmi26_cv_vs_tier_archaeology.png)

## 4. Cycle 2 Full 13-Contender Bench-V2 & ELO Ledger (`c2_summary.json`)

**Hyperparameters and Ensemble Configuration (`c2_meta`)**:
- `MSCP-FPNet` architecture: `42,606,271` parameters (`85.25 MB` FP16 / `85.3 MB` full checkpoint), up to `8` scans/mol, `128` peaks/scan (`spec128` CSR storage: `107,298,967` peaks, `858.4 MB`), trained in `bfloat16` on L4 GPU (`1,320.3s` C2 full run, `loss=2.1788`, `acc_con=0.6836`).
- `IsoDiff-Net`: formula-masked dual-attention listwise set-transformer comparing candidates within one query's slate.
- 4-family ranker blend weights (`[LGBM, CatBoost, XGBoost, IsoDiff-Net]`): `[0.35, 0.20, 0.20, 0.25]`
- Forward simulator rerank weights (`[ICEBERG, GLACIER]`): `[0.65, 0.65]` (`1,226` multi-isomer eligible molecules; `ICEBERG` cov `616/1,226`, `GLACIER` cov `1,225/1,226`)
- Rank-1 lock guard: triggered when direct spectral `wc >= 0.96` with score gap `>= 0.08`
- PubChem prior blending weight: `pubchem_prior_w = 0.25`
- Feature matrix dims: `61` features (With-Prior) / `48` features (Prior-Free); `mscp_elem_is_log1p = false`; total script eval elapsed `3525.2s`.

| Contender (`Bench-V2`, `n=1,450`) | ID Fold0 (`1,200`) | ID timsTOF (`600`) | NP250 FoldSafe (`250`) | LowCit Novel (`967`) | Composite Bench-V2 | Top-1 All | Bradley-Terry ELO (Win %) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `C2_FullSwarm_ICE_GL` | **`0.90172`** | **`0.93928`** | **`0.90827`** | **`0.90938`** | **`0.90582`** | **`0.84483`** | **`7715.1` (`99.69%`)** |
| `C2_MetaBlend_Plus_GL` | `0.89697` | `0.93448` | `0.90622` | `0.90480` | `0.90231` | `0.83724` | `7306.6` (`91.97%`) |
| `C2_MetaBlend_Plus_ICE` | `0.88618` | `0.93456` | `0.87937` | `0.89920` | `0.88507` | `0.81379` | `6877.3` (`83.06%`) |
| `C2_LGBM_WithPrior` | `0.87779` | `0.92137` | `0.88162` | `0.89346` | `0.88186` | `0.80483` | `6430.0` (`70.83%`) |
| `C2_4Fam_MetaBlend` | `0.87749` | `0.92291` | `0.87937` | `0.89114` | `0.88038` | `0.80276` | `6355.5` (`68.19%`) |
| `C2_XGB_WithPrior` | `0.87787` | `0.92264` | `0.86062` | `0.89259` | `0.87231` | `0.80069` | `6139.3` (`60.61%`) |
| `C2_IsoDiff_WithPrior` | `0.84304` | `0.90247` | `0.87580` | `0.86107` | `0.86048` | `0.76414` | `5336.5` (`41.67%`) |
| `C2_CatBoost_WithPrior` | `0.87606` | `0.91942` | `0.83325` | `0.88958` | `0.85882` | `0.79034` | `5774.4` (`50.64%`) |
| `C2_LGBM_PriorFree` | `0.85300` | `0.92121` | `0.61089` | `0.88604` | `0.74900` | `0.72345` | `4877.6` (`33.33%`) |
| `C2_IsoDiff_PriorFree` | `0.83417` | `0.90534` | `0.58640` | `0.86890` | `0.72788` | `0.69517` | `4360.6` (`25.00%`) |
| `C2_DualFP_Ensemble` | `0.79854` | `0.86918` | `0.54831` | `0.83128` | `0.69085` | `0.64552` | `3685.5` (`14.22%`) |
| `C2_FPNet_Fold0` | `0.79280` | `0.86479` | `0.55547` | `0.82483` | `0.69081` | `0.63172` | `3536.1` (`10.78%`) |
| `C2_MSCP_FPNet_FoldSafe` | `0.70583` | `0.77448` | `0.43013` | `0.73831` | `0.58664` | `0.52897` | `1800.0` (`0.00%`) |

**Out-of-Pool `NP250` Rescue Stress Test (`out_of_pool_pubchem_np250`)**:
- `fold0_prior_free_mrr25 = 0.29229`
- `fold0_plus_0.25_prior_mrr25 = 0.88910`
- `fold0_plus_0.50_prior_mrr25 = 0.94567`
- *Methodological caveat*: The ELO ratings above are fitted across `300` stratified bootstrap subsamples drawn with replacement from the same `1,450` `Bench-V2` compounds; overlapping subsamples quantify internal ranking stability rather than 300 independent validation trials.

![Cycle 2 Bench-V2 Ablation Cascade and Compute Economics](./assets/casmi26_c2_ablation_and_cost.png)

![Cycle 2 Pareto Frontier and 300-Slice ELO Arena](./assets/casmi26_pareto_elo_arena.png)

## 5. Cycle 3 Hard-Isomer `MSCP-FPNet-v2` Gate & Full-Data Checkpoint (`c3_mscp_v2_gate.json`)

Hypothesis: replacing random in-batch negatives with `K=16` same-formula hard negative decoys forces Head C (`256-d` contrastive isomer bi-encoder) to attend to fine fragmentation differences between exact-mass isomers (`step=2304`, `844.8s` L4).

| Checkpoint / Blend (Zero-Leak) | ID Fold0 MRR (Top-1) | NP250 MRR (Top-1) | LowCit MRR | Balanced `50/50` Composite | Delta vs Baseline |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `c2_mscp_headA` | `0.70583` (`0.5783`) | `0.43013` (`0.2920`) | `0.73831` | `0.56798` | Reference C2 Head A |
| `c2_mscp_headAC` | `0.72193` (`0.6000`) | `0.43457` (`0.2760`) | `0.75593` | `0.57825` | `+0.01027` over Head A |
| `v2_headA_only` | `0.73031` (`0.6150`) | `0.44829` (`0.2960`) | `0.76264` | `0.58930` | `+0.02132` over `c2_headA` |
| `v2_headAC` | `0.74938` (`0.6400`) | `0.47288` (`0.3200`) | `0.78280` | `0.61113` | `+0.03288` over `c2_headAC` |
| `v2_headAC_hiCon` | `0.75544` (`0.6483`) | `0.46732` (`0.3120`) | `0.79057` | **`0.61138`** | **`+0.03313`** over `c2_headAC` |
| `fpnet_fold0` *(Baseline)* | `0.79280` (`0.6850`) | `0.55547` (`0.3760`) | `0.82483` | `0.67414` | Standalone FPNet |
| `c2_blend_fp_mscp` | `0.81288` (`0.7158`) | `0.56140` (`0.3960`) | `0.84457` | `0.68714` | `+0.01300` over `fpnet_fold0` |
| `blend_fp_v2_0.25_0.15` | **`0.81635`** (`0.7175`) | **`0.57534`** (`0.4040`) | **`0.84652`** | **`0.69585`** | **`+0.02171`** (`+0.00871` vs C2 blend) |

**Full-Data `MSCP-FPNet-v2` Production Checkpoint (`--mode full`)**:
- Trained on `274,178` unique canonical molecules / `2,539,303` filtered scans (`step=2100`, `840.1s` on `casmi-l4`).
- Logged training accuracies: `acc_fp = 0.7761`, `acc_con = 0.7920`.
- Saved weight artefact on L4 workspace: `/content/casmi26/c3_models/mscp_v2_full.pt` (`85.3 MB`).

## 6. Engineering Fixes & Debugging Ledger

1. **DreaMS `float16` NaN Overflow**: Inferring [DreaMS](https://github.com/pluskal-lab/DreaMS) in `float16` triggered `NaN` activations inside transformer attention projections on high-intensity peaks; pinned inference strictly to `bfloat16` on L4 GPU and `float32` on CPU.
2. **Python 3.13 + Forward Simulator Dependency Conflict**: Running [ICEBERG](https://iceberg-ms.mit.edu/) and [GLACIER](https://arxiv.org/html/2606.29161v1) alongside pinned `RDKit 2026.03.3` inside one environment hit `numpy`/package version collisions. Isolated both simulators under `/tmp/ice_site` with dedicated wheel isolation cleanly preserving zero version pollution for `metric_key` hashing.
3. **Pinned RDKit Kaggle Wheel**: Installed `/kaggle/input/datasets/dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets/rdkit-2026-3-3-wheel/rdkit-2026-3-3-cp313-cp313-manylinux_2_28_x86_64.whl` at kernel init (`[INIT] Active RDKit version: 2026.03.3`) so submission key deduplication matches offline CV exactly.
4. **Kaggle `v2` T4 Queue Timeout -> CPU Fallback**: Pushing `arkaung/casmi26-v2-frontier-nb` (`kernelId: 150097204`, `Tesla T4`) remained `QUEUED` past `900s`. Switched cleanly to `arkaung/casmi26-v2-frontier-cpu` (`kernelId: 150099769`, `enable_gpu: false`), which started running within `25s`, initialized `12` memory-mapped PubChem bins (`105.9M` index), produced `400` verified submission rows with `3,225` PubChem rescues in `1019.9s` (`0` tracebacks), while intentionally setting `ICEBERG cov=0/400` and `GLACIER cov=0/400` to fit safely inside CPU latency bounds.

## 7. Compute Cost Benchmark & Kaggle Submission Ledger

| Benchmark Item | Hardware Backend | Measured Runtime / Throughput | Compute Unit Cost |
| :--- | :--- | :--- | :--- |
| `MSCP-FPNet` Inference (`400` mols, `c2_compute_bench.json`) | Colab L4 GPU (`22 GB`) | `0.343s` (`42.66x` speedup vs CPU) | `0.00026 CU / 400 mols` (`2.73 CU/hr`) |
| `MSCP-FPNet` Inference (`400` mols, `c2_compute_bench.json`) | Devbox CPU (`2 vCPU`) | `14.635s` | Local CPU baseline |
| `ICEBERG` Forward Simulator (`616 / 1,226` eval, `162/162` test) | Colab L4 (`4.86 GB VRAM`) | `51.7 pred/s` eval (`60.6 pred/s` / `252s` test) | Amortized in `casmi-l4` session (`133.36 CU` total across C0-C3) |
| `GLACIER` Forward Simulator (`1,225 / 1,226` eval, `162/162` test) | Colab L4 (Py3.13 `/tmp/ice_site`) | `117.3 pred/s` eval (`96.5 pred/s` / `156s` test) | Fastest multi-adduct physical scorer |
| Kaggle `v2` End-to-End Inference (`400` mols) | Kaggle CPU Worker (`32-bit fp32`) | `1019.9s` (`~17m`), `3,225` PubChem hits | `0` CU (Kaggle quota slot `2/5`) |

| Submission Version | Kernel Slug & Ref | Configuration Summary | Bench-V1 / Bench-V2 Ref | External Kaggle Public LB & Rank |
| :--- | :--- | :--- | :--- | :--- |
| `v1` | `arkaung/casmi26-v1-zero-leak-baseline` (`ref=59426004`) | CPU Prior-Free (`1.13M` pool, no PubChem Channel B, no `MSCP-FPNet`, no `ICE/GL`) | Bench V1 prior-free `0.49702` | **`0.119`** (Rank `6541 / 6997`) |
| `v2` | `arkaung/casmi26-v2-frontier-cpu` (`ver=1`, `ref=59457362`) | `FPNet + MSCP-FPNet + DreaMS + 4-Fam MetaRankers + 105.9M PubChem (3,225 hits)` | Bench V2 4-Fam `0.88038` | **Pending scoring** (Audited OK, `400` rows) |

![CASMI 2026 Kaggle Public LB vs Offline Validation Trajectory](./assets/casmi26_kaggle_climb.png)
