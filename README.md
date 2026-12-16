# CARP - Trustworthy Multi-Domain Cardiac Risk Prediction

Implementation of the research brief in `BRIEF.md`, currently through **Stage 5b**:
Stage 1 setup and audit, Stage 2 nested-CV domain ablation, Stage 3 leakage audit,
Stage 4 cross-hospital testing with recalibration, Stage 5a shared-feature
direction checks, calibrated risk tiers, and split-conformal uncertainty, and
Stage 5b SHAP explanations with fold-stability checks.

Main cohort: Z-Alizadeh Sani extension (UCI 411). External cohort: Heart Disease,
four sites (UCI 45). Task: CAD diagnosis, defined as >=50% angiographic narrowing.

## Layout

```
data/raw/            # untouched downloads (never edited)
data/processed/      # cleaned modelling tables
notebooks/           # exploratory work (stages 2+)
src/                 # data.py, audit.py, versions.py, run_stage1.py, cv.py, stage2.py, stage3.py, shared.py, stage4.py, stage5a.py, stage5b.py
configs/             # feature_groups.yaml, tiers.yaml
reports/             # audit.md, versions.txt, stage2_*, stage3_*, stage4_*, stage5_*, stage5b_*, shap_examples.csv, shared_features.md, shared_feature_direction.csv
reports/figures/     # figures (stages 2+)
requirements.txt
README.md
```

## Setup

Python 3.11, dependencies managed with `uv`:

```bash
uv venv --python 3.11 .venv
# Windows
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
# macOS / Linux
uv pip install --python .venv/bin/python -r requirements.txt
```

## Run Stage 1

One command (versions -> download -> audit/clean):

```bash
# Windows
.venv/Scripts/python.exe -m src.run_stage1
# macOS / Linux
.venv/bin/python -m src.run_stage1
```

Or step by step:

```bash
python -m src.data       # data/raw/zas_raw.csv, data/raw/hd_raw.csv
python -m src.audit      # reports/audit.md + data/processed/*.csv
python -m src.versions   # reports/versions.txt (includes data SHA-256)
```

`src.versions` can run at any time; running it after the audit is what fills in
the checksums of the generated files.

Raw files are write-once: a second run skips them. Use `python -m src.data --force`
only if you deliberately need to re-download (that changes the raw inputs).

## Outputs of Stage 1

| file | contents |
|---|---|
| `data/raw/zas_raw.csv` | UCI 411, 303 x 59, `Cath` label and leak columns included |
| `data/raw/hd_raw.csv` | UCI 45, 920 x 15 (14 standard columns + `site`) |
| `data/processed/zas_clean.csv` | 303 x 56: 55 features + `target` (LAD/LCX/RCA/Cath dropped) |
| `data/processed/hd_clean.csv` | 920 x 15: 13 features + `site` + `target` (`num` binarised) |
| `reports/audit.md` | schema, missingness, duplicates, class balance, leak audit, warnings |
| `reports/versions.txt` | Python/platform, resolved package versions, raw-file SHA-256 |
| `configs/feature_groups.yaml` | all 55 ZAS features mapped to 4 clinical domains |

## Stage 2 - Domain ablation (nested CV)

Run: `python -m src.stage2` (reads only `data/processed/zas_clean.csv`; Heart
Disease is untouched).

Protocol: repeated stratified 5-fold CV, 5 repeats (seed 42), with an inner
3-fold `GridSearchCV` (scoring ROC-AUC) refit inside every outer training fold.
All imputation, scaling and one-hot encoding live inside the sklearn `Pipeline`;
the constant `Exertional CP` drop and the `Fmale -> Female` fix are pipeline
steps too, so the processed CSV is not edited. Models: L2 Logistic Regression,
RandomForest (150 trees), XGBoost. Threshold 0.5; 95% CIs from 1,000
patient-level cluster bootstrap resamples.

Feature sets: A = demographics + symptoms (30), B = A + ECG (37),
C = A + lab/echo (47), D = all four (54).

Pooled out-of-fold ROC-AUC (95% CI):

| feature set | LogReg | RandomForest | XGBoost |
| --- | --- | --- | --- |
| A demo+symptoms | 0.899 [0.859, 0.932] | 0.896 [0.852, 0.934] | 0.868 [0.825, 0.909] |
| B +ECG | **0.919 [0.885, 0.950]** | 0.900 [0.858, 0.935] | 0.885 [0.845, 0.922] |
| C +lab/echo | 0.905 [0.868, 0.937] | 0.913 [0.878, 0.943] | 0.897 [0.857, 0.933] |
| D all four | 0.918 [0.885, 0.947] | 0.914 [0.879, 0.945] | 0.899 [0.860, 0.936] |

Model-averaged shifts vs A: +0.014 for ECG, +0.018 for lab/echo, +0.023 for all
four. All shifts are within the ~0.034 typical bootstrap half-width, so this
303-patient ablation does not show a reliable domain gain; the intervals overlap.

Outputs: `reports/stage2_results.csv` (96 metric rows with CIs),
`reports/oof_predictions.csv` (18,180 OOF probabilities) and
`reports/figures/domain_ablation.png`. Runtime on this machine: 13.5 min for the
nested CV plus 1.9 min for the bootstrap.

## Stage 3 - Leakage audit

Run: `python -m src.stage3` (reads only `data/processed/zas_clean.csv` and
Stage 2's set-D OOF file; Heart Disease is untouched). Runtime on this machine:
10.8 min.

Stage 3 measures how much three common leakage mistakes inflate reported scores.
`CORRECT` is loaded from Stage 2's `reports/oof_predictions.csv` and is not
refitted. `SMOTE_IN_FOLDS` is also valid. The other three are deliberately wrong
and carry `INTENTIONALLY LEAKY, FOR AUDIT ONLY` in code and in every output row.

| variant | order of operations | status |
|---|---|---|
| `CORRECT` | outer split -> in-fold impute/encode/scale -> inner GridSearchCV -> predict untouched test; loaded from Stage 2 | valid |
| `SMOTE_IN_FOLDS` | outer split -> in-fold impute/encode/scale -> SMOTE on training fold only -> predict untouched test | valid |
| `WRONG_SMOTE_FIRST` | impute/encode/scale on all 303 rows -> SMOTE all rows to 432 -> outer split 432 -> score test rows including 129 synthetic | INTENTIONALLY LEAKY |
| `WRONG_SELECT_FIRST` | `SelectKBest(f_classif, k=20)` on all 303 labels -> outer split -> normal in-fold CV | INTENTIONALLY LEAKY |
| `WRONG_BOTH` | select on all labels -> global SMOTE to 432 -> outer split -> score including synthetic | INTENTIONALLY LEAKY |

Verified order and leakage checks:

- `CORRECT` loads 1,515 set-D OOF rows per model and reproduces the Stage 2 AUCs:
  0.918035 LogReg, 0.913699 RandomForest, 0.899413 XGBoost (the Stage 2 CSV
  rounds XGBoost to 0.899411).
- `SMOTE_IN_FOLDS` uses `imblearn.pipeline.Pipeline` with SMOTE as a step after
  preprocessing; outer test folds contain only original rows, and the outer
  303-row splits are identical to Stage 2.
- `WRONG_SMOTE_FIRST` and `WRONG_BOTH` produce 432 rows (216 CAD / 216 normal);
  the original 303 rows stay unchanged and first, and every outer test fold
  contains 19-33 synthetic rows (25.8 on average). Scoring therefore includes
  synthetic data in every fold.
- `WRONG_SELECT_FIRST` and `WRONG_BOTH` fit `SelectKBest` once on all 303 labels
  x 77 encoded columns. The 20 selected columns are:
  `Age, DM, HTN, BP, PR, Typical Chest Pain, Q Wave, Tinversion, FBS, ESR, K,
  EF-TTE, Region RWMA, Diastolic Murmur_N, Diastolic Murmur_Y, Atypical_N,
  Atypical_Y, Nonanginal_N, Nonanginal_Y, VHD_Severe`.
- SHA-256 checksums of `data/raw/*` and `data/processed/*` are unchanged.

ROC-AUC (pooled OOF, 95% CI):

| variant | LogReg | RandomForest | XGBoost |
| --- | --- | --- | --- |
| CORRECT | 0.918 [0.885, 0.947] | 0.914 [0.879, 0.945] | 0.899 [0.860, 0.936] |
| SMOTE_IN_FOLDS | 0.921 [0.887, 0.949] | 0.919 [0.885, 0.949] | 0.915 [0.879, 0.947] |
| WRONG_SMOTE_FIRST | 0.952 [0.933, 0.971] | 0.972 [0.959, 0.983] | 0.970 [0.957, 0.981] |
| WRONG_SELECT_FIRST | 0.918 [0.885, 0.946] | 0.918 [0.882, 0.948] | 0.900 [0.859, 0.933] |
| WRONG_BOTH | 0.940 [0.919, 0.960] | 0.963 [0.947, 0.978] | 0.960 [0.943, 0.974] |

Accuracy (pooled OOF, 95% CI):

| variant | LogReg | RandomForest | XGBoost |
| --- | --- | --- | --- |
| CORRECT | 0.836 [0.801, 0.874] | 0.856 [0.817, 0.892] | 0.862 [0.828, 0.896] |
| SMOTE_IN_FOLDS | 0.863 [0.827, 0.896] | 0.867 [0.830, 0.901] | 0.873 [0.840, 0.907] |
| WRONG_SMOTE_FIRST | 0.898 [0.869, 0.923] | 0.917 [0.893, 0.939] | 0.906 [0.883, 0.928] |
| WRONG_SELECT_FIRST | 0.855 [0.818, 0.888] | 0.867 [0.832, 0.902] | 0.856 [0.820, 0.891] |
| WRONG_BOTH | 0.865 [0.832, 0.895] | 0.905 [0.878, 0.930] | 0.896 [0.870, 0.922] |

Mean inflation vs CORRECT (wrong - correct, averaged over the three models):

| wrong variant | ROC-AUC | Accuracy | Recall | F1 |
| --- | --- | --- | --- | --- |
| WRONG_SMOTE_FIRST | +0.054 | +0.055 | -0.041 | +0.006 |
| WRONG_SELECT_FIRST | +0.001 | +0.008 | -0.010 | +0.004 |
| WRONG_BOTH | +0.044 | +0.037 | -0.050 | -0.011 |

Per-model inflation and CIs are in `reports/stage3_inflation.csv`. Details that
matter:

- SMOTE-first inflated ROC-AUC by +0.034 LogReg, +0.058 RandomForest and +0.070
  XGBoost, and accuracy by +0.044 to +0.062. Every per-model AUC inflation CI is
  above zero (+0.001 to +0.112).
- Selecting the top 20 features on all labels was essentially neutral here:
  mean AUC +0.001 (per-model -0.000 to +0.004, all CIs cross zero), mean accuracy
  +0.008. This 303-row cohort does not show the selection leak inflating AUC,
  even though the order is wrong.
- Doing both inflated mean AUC +0.044 and accuracy +0.037, but lowered mean
  recall by 0.050 and F1 by 0.011.

4-line plain-English summary:

1. SMOTE on all 303 rows before splitting inflated mean ROC-AUC by **+0.054**
   and accuracy by **+0.055**; recall fell by 0.041.
2. Selecting the top 20 features on all labels had essentially no effect:
   **+0.001** AUC and **+0.008** accuracy, with CIs mostly crossing zero.
3. Doing both inflated AUC by **+0.044** and accuracy by **+0.037**, but lowered
   recall by 0.050 and F1 by 0.011.
4. SMOTE inside training folds moved AUC by **+0.008** and accuracy by **+0.016**
   vs CORRECT, well below the SMOTE-first gaps of +0.054 AUC and +0.055 accuracy.

Important caveat: `WRONG_SMOTE_FIRST` and `WRONG_BOTH` are scored on 432-row
pools that are 50/50 CAD/normal because the 129 synthetic rows are normal. That
is the leaky protocol's own test distribution, not the real 216/87 cohort.
Accuracy rises partly because the test set is balanced, while recall falls
because the model sees more normal training examples. Their CIs use a 432-row
cluster bootstrap; `CORRECT`, `SMOTE_IN_FOLDS` and `WRONG_SELECT_FIRST` use a
303-patient cluster bootstrap. Inflation CIs are paired for
`WRONG_SELECT_FIRST` and independent-draw for the two SMOTE-first variants,
because those variants do not evaluate the same row population.

The wrong variants also fit imputation/one-hot globally (and scale numeric
features for LogReg before SMOTE) to create a numeric matrix; that global
preprocessing is part of the leaky order and is printed by the run.
`SelectKBest` operates on 77 encoded columns, so the "20 features" are 20
encoded numeric/one-hot columns, not 20 raw variables. Do not use any `WRONG_*`
row as a performance estimate.

Outputs: `reports/stage3_results.csv` (60 metric rows), 
`reports/stage3_inflation.csv` (36 inflation rows), 
`reports/stage3_oof_predictions.csv` (26,595 OOF probabilities, audit trail) and
`reports/figures/leakage_inflation.png`.

## Stage 4 - Cross-hospital testing and recalibration

Run: `python -m src.shared` (writes the mapping report), then
`python -m src.stage4`. Both read only `data/processed/zas_clean.csv` and
`data/processed/hd_clean.csv`; neither processed file is modified. Runtime for
the full Stage 4 run was about 11 minutes on this machine.

### Shared features

`reports/shared_features.md` is generated from the real files. The core five are
`age`, `sex` (Male=1/Female=0, with the ZAS `Fmale` typo fixed), `sbp` (ZAS `BP`;
HD `trestbps`, with HD `trestbps==0` treated as missing), `high_fbs` (ZAS
`FBS>120`; HD `fbs` already 0/1), and `typical_cp` (ZAS `Typical Chest Pain`;
HD `cp==1`). The sensitivity set adds `stt` (ZAS `St Depression==1` or
`Tinversion==1`; HD `restecg==1`).

Final count: **5 core shared features** and **6 with the ST-T sensitivity
feature**. The model matrices contain deterministic missing indicators
(`sbp_missing`, `high_fbs_missing`, and `stt_missing` when ST-T is included), so
the pipelines receive **7 inputs for core5** and **9 for core5+STT**. This is
needed because a ZAS-only training fold has no missing values from which an
imputer could learn indicators, yet HD test rows do have missing values.

The important limitation is that these are not clinically equivalent variables:

- `typical_cp` is the biggest problem. ZAS has typical chest pain in 164/303
  patients (54.1%); HD has `cp==1` in only 46/920 (5.0%). The same column name
  does not mean the same case mix.
- `stt` is a rough proxy: ZAS ORs two ECG findings (`St Depression`,
  `Tinversion`), while HD uses one three-level `restecg` variable. It is a
  sensitivity analysis, not an equivalent feature.
- `high_fbs` is a binarised glucose value in ZAS and an already-binarised flag in
  HD. `sbp` mixes two cohorts with different measurement and recording practice.
- The shared set has no labs, echo, detailed ECG morphology, or site information.
  A cross-cohort result from five features is a domain-shift stress test, not a
  clinical external validation.

### Protocol

- Models: L2 Logistic Regression and RandomForest only. Every data-dependent
  step is inside the sklearn `Pipeline`:
  `SharedFeatureBuilder -> SimpleImputer(median) -> [StandardScaler for LogReg]
  -> model`.
- Hyperparameters: 5-fold `GridSearchCV` (ROC-AUC) on the training rows only.
  The selected settings are recorded in `reports/stage4_results.csv`.
- Seed 42 throughout. ROC-AUC CIs use 1,000 patient bootstrap resamples,
  stratified by site for pooled HD so the site sizes are preserved.
- Threshold 0.5 for sensitivity and specificity.
- Experiment A: train on all 303 ZAS patients, test each HD site and pooled HD.
- Experiment B: leave-one-HD-site-out; train on the other three sites, test the
  held-out site.
- Experiment C: train on pooled HD, test ZAS.
- Calibration slope/intercept: unregularized logistic regression of the true
  label on `logit(predicted probability)`.
- Recalibration (A and B, per target site): 200 repeats of a stratified 20%
  recalibration set and 80% evaluation set; fit a new intercept and slope on
  `logit(p)`, apply to the 80%, and report the mean with the 2.5th-97.5th
  percentile across repeats. Pooled HD is not recalibrated because one pooled
  intercept would mix four different case mixes. AUC is rank-based, so
  recalibration cannot change it.

### ROC-AUC by target (95% site-stratified bootstrap CI)

| experiment | target | LR core5 | RF core5 | LR core5+STT | RF core5+STT |
|---|---|---|---|---|---|
| A | Cleveland | 0.639 [0.579, 0.701] | 0.663 [0.603, 0.722] | 0.647 [0.586, 0.710] | 0.656 [0.594, 0.718] |
| A | Hungarian | 0.645 [0.582, 0.710] | 0.648 [0.582, 0.709] | 0.636 [0.571, 0.702] | 0.608 [0.538, 0.675] |
| A | Switzerland | 0.575 [0.280, 0.829] | 0.499 [0.250, 0.733] | 0.541 [0.261, 0.819] | 0.498 [0.216, 0.778] |
| A | VA | 0.613 [0.522, 0.702] | 0.619 [0.526, 0.710] | 0.585 [0.496, 0.676] | 0.597 [0.507, 0.685] |
| A | Pooled HD | 0.670 [0.633, 0.707] | **0.687 [0.649, 0.721]** | 0.673 [0.636, 0.711] | 0.675 [0.637, 0.712] |
| B | Cleveland | 0.704 [0.648, 0.760] | 0.681 [0.621, 0.740] | **0.705 [0.649, 0.762]** | 0.686 [0.629, 0.746] |
| B | Hungarian | 0.678 [0.614, 0.739] | 0.680 [0.619, 0.739] | **0.685 [0.620, 0.746]** | 0.672 [0.607, 0.731] |
| B | Switzerland | 0.489 [0.208, 0.740] | 0.438 [0.198, 0.648] | 0.488 [0.205, 0.749] | 0.445 [0.246, 0.615] |
| B | VA | 0.609 [0.518, 0.696] | 0.627 [0.542, 0.709] | 0.605 [0.514, 0.690] | 0.621 [0.533, 0.708] |
| C | ZAS | 0.594 [0.526, 0.661] | 0.591 [0.522, 0.657] | 0.603 [0.535, 0.671] | **0.637 [0.571, 0.700]** |

AUCs are low everywhere, and the best pooled-HD result is 0.687. The bootstrap
intervals are wide enough that site rankings are not stable, but the overall
level is clearly below the within-ZAS Stage 2 performance. That comparison is
not apples-to-apples: Stage 2 used up to 54 ZAS features, while Stage 4 has only
five shared features.

### Detailed results for the primary display (LogReg, core5+STT)

Primary display is used for the figures and this table; all four feature-set /
model combinations are in the CSV.

| exp | target | n | observed | mean predicted | AUC [95% CI] | Brier | cal slope | cal intercept | sens | spec |
|---|---|---|---|---|---|---|---|---|---|---|
| A | Cleveland | 303 | 0.459 | 0.430 | 0.647 [0.586, 0.710] | 0.252 | 0.35 | -0.06 | 0.439 | 0.726 |
| A | Hungarian | 294 | 0.361 | 0.355 | 0.636 [0.571, 0.702] | 0.223 | 0.53 | -0.24 | 0.292 | 0.862 |
| A | Switzerland | 123 | 0.935 | 0.469 | 0.541 [0.261, 0.819] | 0.321 | 0.21 | +2.71 | 0.383 | 0.500 |
| A | VA | 200 | 0.745 | 0.634 | 0.585 [0.496, 0.676] | 0.221 | 0.26 | +0.91 | 0.752 | 0.353 |
| A | Pooled HD | 920 | 0.553 | 0.456 | 0.673 [0.636, 0.711] | 0.245 | 0.52 | +0.33 | 0.487 | 0.737 |
| B | Cleveland | 303 | 0.459 | 0.547 | 0.705 [0.649, 0.762] | 0.225 | 1.57 | -0.52 | 0.777 | 0.463 |
| B | Hungarian | 294 | 0.361 | 0.498 | 0.685 [0.620, 0.746] | 0.233 | 0.70 | -0.62 | 0.726 | 0.559 |
| B | Switzerland | 123 | 0.935 | 0.615 | 0.488 [0.205, 0.749] | 0.193 | -0.18 | +2.77 | 0.800 | 0.250 |
| B | VA | 200 | 0.745 | 0.637 | 0.605 [0.514, 0.690] | 0.196 | 0.97 | +0.54 | 0.940 | 0.137 |
| C | ZAS | 303 | 0.713 | 0.460 | 0.603 [0.535, 0.671] | 0.279 | 0.42 | +1.02 | 0.472 | 0.609 |

The failure is mainly calibration, not only ranking. ZAS->pooled HD predicts
0.456 against an observed 0.553 (under-predicts by 0.098). The direction flips
across feature sets: core5 LogReg over-predicts Cleveland/Hungarian, while
core5+STT under-predicts every A target. The severe under-prediction in
Switzerland and VA is consistent. Reverse HD->ZAS predicts 0.460 against 0.713
(under-predicts by 0.253).

### Recalibration (primary display: LogReg, core5+STT)

Cells are mean [2.5th, 97.5th percentile] across 200 stratified 20/80 repeats.
The 80% evaluation set is disjoint from the recalibration set.

| exp | target | Brier before | Brier after | slope before | slope after |
|---|---|---|---|---|---|
| A | Cleveland | 0.251 [0.204, 0.306] | 0.242 [0.226, 0.273] | 0.41 [-0.09, 1.09] | 1.42 [-0.19, 4.66] |
| A | Hungarian | 0.222 [0.179, 0.262] | 0.218 [0.197, 0.247] | 0.56 [0.04, 1.20] | 1.14 [0.06, 3.03] |
| A | Switzerland | 0.322 [0.246, 0.398] | 0.076 [0.073, 0.082] | 0.82 [-1.56, 3.89] | -4.24 [-43.83, 22.72] |
| A | VA | 0.221 [0.168, 0.275] | 0.187 [0.179, 0.206] | 0.31 [-0.29, 1.11] | 1.87 [-0.64, 9.21] |
| B | Cleveland | 0.225 [0.197, 0.255] | 0.217 [0.183, 0.265] | 1.63 [0.65, 2.75] | 1.07 [0.35, 2.05] |
| B | Hungarian | 0.232 [0.186, 0.272] | 0.210 [0.184, 0.241] | 0.74 [0.25, 1.40] | 1.11 [0.30, 2.42] |
| B | Switzerland | 0.197 [0.147, 0.251] | 0.075 [0.074, 0.081] | -0.45 [-5.51, 2.85] | -4.04 [-35.31, 19.08] |
| B | VA | 0.195 [0.171, 0.217] | 0.184 [0.170, 0.208] | 1.05 [-0.34, 2.97] | 1.35 [-0.26, 5.52] |

| exp | target | intercept before | intercept after | pred before | pred after | observed |
|---|---|---|---|---|---|---|
| A | Cleveland | -0.03 [-0.18, 0.36] | 0.09 [-0.18, 0.80] | 0.431 | 0.460 | 0.459 |
| A | Hungarian | -0.25 [-0.56, 0.16] | 0.04 [-0.55, 1.09] | 0.354 | 0.361 | 0.356 |
| A | Switzerland | 4.02 [2.38, 7.05] | 15.93 [-59.32, 122.48] | 0.467 | 0.939 | 0.920 |
| A | VA | 0.94 [0.51, 1.30] | -0.85 [-8.39, 1.82] | 0.634 | 0.743 | 0.750 |
| B | Cleveland | -0.53 [-0.91, -0.29] | 0.01 [-0.21, 0.33] | 0.548 | 0.460 | 0.459 |
| B | Hungarian | -0.65 [-0.89, -0.49] | 0.03 [-0.41, 0.73] | 0.495 | 0.359 | 0.356 |
| B | Switzerland | 3.18 [1.89, 7.83] | 14.09 [-49.48, 99.31] | 0.615 | 0.939 | 0.920 |
| B | VA | 0.55 [-0.41, 1.30] | -0.31 [-4.36, 1.40] | 0.637 | 0.744 | 0.750 |

Recalibration fixes the average level: excluding Switzerland, Brier improves
from 0.226 to 0.211 in every site/config, the absolute predicted-observed gap
falls from 0.091 to 0.004, and calibration slope moves from 0.79 to 1.31 on
average (closer to 1 in 17/24 site/configs). It is not a free fix: the slope
overshoots on average and the repeat intervals are wide. Switzerland is
pathological: its Brier looks excellent after recalibration only because 92-94%
of the evaluation rows are disease, while the post-recalibration slope is about
-6.3 and the intercept about +21.1. That is not a usable calibration model.
Recalibration is a post-hoc local correction fitted on 20% of the target cohort;
it does not turn this into an externally validated model.

### 5-line plain-English summary

1. AUC does not hold up across hospitals: ZAS->HD averages 0.619 (site/config
   range 0.498-0.687), leave-one-site-out HD averages 0.613 (0.438-0.705),
   HD->ZAS averages 0.606, and the best pooled-HD AUC is only 0.687.
2. Calibration is also off: ZAS->HD has a mean predicted-minus-observed gap of
   -0.098 (range -0.466 to +0.195), and leave-one-site-out has a gap of -0.045
   (range -0.340 to +0.159).
3. Recalibration mostly fixes the level: excluding Switzerland, mean Brier
   0.226->0.211 (better in 24/24 site-configs), absolute predicted-observed gap
   0.091->0.004, and slope 0.79->1.31 (closer to 1 in 17/24 site-configs).
4. Switzerland is not trustworthy: only 8 normal patients, mean AUC 0.497
   (CI span 0.198-0.829), mean calibration gap -0.369; its apparent Brier gain
   0.242->0.075 comes with slope -6.3 and intercept +21.1, so the recalibration
   is unstable.
5. The rough ST-T proxy changes mean AUC by -0.004 and mean absolute calibration
   gap by -0.005; treat core5+STT as a sensitivity analysis, not a validated
   equivalent feature set.

Figures show the primary LogReg + core5+STT display so they remain readable.
All four feature-set/model combinations are in the CSVs. `calibration_by_site.png`
shows 2 experiments x 4 sites reliability curves before/after recalibration;
`predicted_vs_observed.png` shows observed vs mean predicted risk per site before
and after. The "after" reliability curve averages each patient's recalibrated
probability over the 200 repeats.

### Outputs

| file | contents |
|---|---|
| `reports/shared_features.md` | generated mapping table, counts, data checks, limitations |
| `reports/stage4_results.csv` | 40 rows: 10 experiment-target rows x 2 feature sets x 2 models, all metrics and CIs |
| `reports/stage4_recalibration.csv` | 160 rows: before/after means and 95% intervals for 5 metrics |
| `reports/figures/calibration_by_site.png` | reliability curves by site, before vs after |
| `reports/figures/predicted_vs_observed.png` | observed vs predicted risk bars by site |

## Stage 5a - Shared-feature direction, risk tiers and conformal uncertainty

Run: `python -m src.stage5a`. Parts 1-2 read only
`data/processed/zas_clean.csv`; Part 0 also reads `data/processed/hd_clean.csv`.
Neither processed file is modified. Runtime on this machine: 34 s.

Protocol:

- Part 0 maps both cohorts with `SharedFeatureBuilder(include_stt=False)` and
  computes the univariate AUC and direction of each core feature independently
  for ZAS and each HD site. Continuous features are split at the dataset/site
  median for the descriptive disease-rate columns.
- Part 1 uses ZAS set D (55 raw features, 54 after the in-pipeline constant
  drop) and the Stage 2 L2 LogReg pipeline. Outer CV is repeated stratified
  5-fold x 5 repeats (seed 42). Inside each outer training fold, 25% is held out
  (stratified) for isotonic calibration, an inner 3-fold `GridSearchCV` selects
  `C` on the other 75%, and the calibrated model predicts the outer test fold.
- Tier cutoffs are selected only from the mean calibrated OOF probability per
  patient (five repeats averaged). The Low cutoff is the highest midpoint whose
  below-cutoff CAD rate is <=10%; the High cutoff is the lowest midpoint whose
  above-cutoff rate is >=90%; Moderate is between them.
- Part 2 uses split conformal prediction on the same 25% calibration sets with
  `alpha = 0.10`. The scores and prediction sets use the base-model probabilities,
  because those same calibration rows fitted the isotonic map. This preserves
  the split-conformal exchangeability guarantee; the isotonic probabilities are
  used only for the risk tiers.
- All CIs use 1,000 patient-level bootstrap resamples (clustered by patient for
  the repeated conformal predictions).

### Part 0 - shared-feature direction

Univariate ROC-AUC against the CAD label:

| dataset | age | sex | systolic BP | high FBS | typical chest pain |
|---|---:|---:|---:|---:|---:|
| ZAS | 0.724 | 0.537 | 0.661 | 0.607 | **0.799** |
| HD: Cleveland | 0.637 | 0.630 | 0.574 | 0.509 | **0.476** |
| HD: Hungarian | 0.587 | 0.627 | 0.586 | 0.543 | 0.500 |
| HD: Switzerland | 0.541 | 0.457 | 0.553 | 0.553 | 0.517 |
| HD: VA | 0.597 | 0.519 | 0.602 | 0.549 | **0.487** |

Typical chest pain, disease rate when present vs absent:

| dataset | n (cp=1) | CAD rate cp=1 | n (cp=0) | CAD rate cp=0 | difference | AUC |
|---|---:|---:|---:|---:|---:|---:|
| ZAS | 164 | 0.939 | 139 | 0.446 | +0.493 | 0.799 |
| HD: Cleveland | 23 | 0.304 | 280 | 0.471 | -0.167 | 0.476 |
| HD: Hungarian | 11 | 0.364 | 283 | 0.360 | +0.003 | 0.500 |
| HD: Switzerland | 4 | 1.000 | 119 | 0.933 | +0.067 | 0.517 |
| HD: VA | 8 | 0.625 | 192 | 0.750 | -0.125 | 0.487 |

**Direction check:** typical chest pain is the only core feature that clearly
reverses in the larger HD sites (ZAS AUC 0.799, with 93.9% CAD when present vs
44.6% absent; Cleveland 0.476, 30.4% vs 47.1%; VA 0.487, 62.5% vs 75.0%), while
sex also dips below 0.5 in Switzerland (0.457), which has only 8 normal patients.

Switzerland's estimates are marked unreliable in the CSV. Its high-FBS AUC also
uses only 48 non-missing rows. The typical-chest-pain reversal is consistent with
the definition/case-mix shift already flagged in Stage 4: ZAS has 164/303
(54.1%) typical chest pain, while HD `cp==1` is only 46/920 (5.0%).

### Part 1 - calibrated risk tiers

Cutoffs selected from mean calibrated OOF probabilities:

- Low: `p < 0.106125`
- High: `p >= 0.489264`
- Moderate: in between

| tier | n | CAD | observed CAD rate [95% CI] | mean predicted |
|---|---:|---:|---:|---:|
| Low | 34 | 3 | 0.088 [0.000, 0.194] | 0.041 |
| Moderate | 45 | 11 | 0.244 [0.122, 0.380] | 0.286 |
| High | 224 | 202 | 0.902 [0.861, 0.939] | 0.907 |

Both rate rules were met and the observed rates rise Low < Moderate < High.
`configs/tiers.yaml` records the cutoffs and rule flags. The High tier is large
(224/303) because the cohort prevalence is 71%; the Low tier is small (34).
`reports/figures/tiers.png` shows the rates with bootstrap CIs.

### Part 2 - split conformal uncertainty

Overall, at `alpha = 0.10`:

- coverage **0.924** [0.900, 0.947];
- uncertain **0.217** of OOF test predictions [0.180, 0.254];
- 328 `{both}` and 0 `{empty}` sets; 1,058 `{CAD}` and 129 `{Normal}`;
- 42.6% of patients had at least one of their five repeats flagged uncertain,
  and 20.1% were flagged in a majority;
- accuracy on non-flagged predictions **0.903** [0.873, 0.932] vs **0.857**
  [0.823, 0.890] on all patients at the calibrated 0.5 threshold. The base-model
  0.5 threshold gives 0.817 accuracy on all patients.

Coverage and flag rate by subgroup (each patient contributes five predictions):

| subgroup | n patients | n predictions | coverage [95% CI] | uncertain [95% CI] | any-repeat uncertain | accuracy not flagged | accuracy all |
|---|---:|---:|---:|---:|---:|---:|---:|
| Female | 127 | 635 | 0.929 [0.893, 0.962] | 0.217 [0.164, 0.269] | 0.394 | 0.909 | 0.876 |
| Male | 176 | 880 | 0.920 [0.885, 0.951] | 0.216 [0.173, 0.264] | 0.449 | 0.899 | 0.843 |
| age <50 | 58 | 290 | 0.903 [0.841, 0.955] | 0.376 [0.293, 0.462] | 0.655 | 0.845 | 0.790 |
| age 50-60 | 116 | 580 | 0.950 [0.922, 0.974] | 0.267 [0.210, 0.326] | 0.500 | 0.932 | 0.893 |
| age >60 | 129 | 645 | 0.910 [0.865, 0.949] | 0.099 [0.062, 0.141] | 0.256 | 0.900 | 0.854 |

Coverage is close to 90% in every subgroup, but the youngest group is flagged
much more often (37.6% of predictions; 65.5% of patients at least once) and has
the lowest non-flagged accuracy. The sex groups are similar.

### 5-line plain-English summary

1. Typical chest pain is the core feature that clearly reverses direction:
   ZAS AUC 0.799 (CAD 93.9% when present vs 44.6% absent), but Cleveland is
   0.476 (30.4% vs 47.1%) and VA is 0.487; sex also dips below 0.5 only in
   Switzerland (0.457), which has 8 normal patients.
2. The OOF tier cutoffs are p < 0.106 for Low and p >= 0.489 for High: 34 Low
   (8.8% CAD), 45 Moderate (24.4%), and 224 High (90.2%); rates rise
   Low < Moderate < High.
3. Split conformal gives 92.4% coverage at alpha=0.10 with 21.7% of OOF test
   predictions flagged uncertain (42.6% of patients had at least one of five
   repeats flagged); accuracy is 90.3% on non-flagged predictions vs 85.7% on
   all.
4. Coverage is 90.3% for age <50, 95.0% for 50-60, and 91.0% for >60; the
   uncertain share falls from 37.6% to 26.7% to 9.9%, while sex groups are
   similar (21.7% female vs 21.6% male).
5. These tiers and flags come from one 303-patient cohort with 61-row
   calibration sets; they are descriptive, the tiers are selected on the same
   OOF data, and the conformal sets use base-model scores because the same rows
   fitted the isotonic calibrator. External validation is still required.

### Outputs

| file | contents |
|---|---|
| `reports/shared_feature_direction.csv` | 25 rows: 5 core features x ZAS/4 HD sites, AUC, direction, rates, reliability |
| `reports/stage5_oof.csv` | 1,515 rows: calibrated and uncalibrated OOF probabilities, conformal sets, fold metadata |
| `configs/tiers.yaml` | Low/High cutoffs, rule flags, tier sizes and rates |
| `reports/stage5_conformal.csv` | overall, sex and age-band coverage/flag/accuracy summaries with bootstrap CIs |
| `reports/figures/tiers.png` | observed CAD rate by tier with 95% CIs |
| `reports/figures/conformal_coverage.png` | coverage and uncertain share by subgroup |

Caveats: the tier rates are apparent because the cutoffs were selected on the
same OOF predictions; they are not an independent validation. Isotonic
calibration uses only 61 rows per fold, so calibrated probabilities are coarse
(many are exactly 0 or 1). The conformal guarantee is marginal over patients and
calibration draws; the subgroup intervals are descriptive, and the high flag
rate in patients under 50 is not by itself evidence of a fairness problem. No
external cohort was used for fitting, tiers or conformal estimation; the HD sites
appear only in the Part 0 direction diagnostic.

## Stage 5b - SHAP explanations and stability

Run: `python -m src.stage5b`. Reads `data/processed/zas_clean.csv`,
`configs/feature_groups.yaml`, `configs/tiers.yaml` and, only to choose the two
examples, `reports/stage5_oof.csv`. The processed CSV is not modified. Runtime on
this machine: 111 s.

Protocol:

- ZAS set D (55 raw features, 54 effective after the in-pipeline constant drop)
  and the Stage 2 model definitions. Outer CV is repeated stratified 5-fold x 5
  repeats (seed 42). Inside each outer training fold, a 3-fold `GridSearchCV`
  selects LogReg `C` or RandomForest `max_depth` on ROC-AUC, exactly as in Stage 2.
- The selected pipeline is refit on the outer training rows, and SHAP is computed
  only on that fold's outer test rows. LogReg uses `shap.LinearExplainer` on the
  transformed features with the full outer-training matrix as background, so the
  values are exact and in log-odds. RandomForest uses `shap.TreeExplainer` and the
  positive (CAD) class, so its values are in probability.
- One-hot SHAP values are summed back to the original feature before any absolute
  value or ranking. Each fold contributes one importance per feature, defined as
  the mean |SHAP| over its test rows. Additivity held in all 50 fold-model fits
  (maximum gap 1.8e-15).
- Stability over the 25 folds uses pairwise Spearman correlation of the 54-feature
  importance rankings (all 300 fold pairs), pairwise top-10 Jaccard overlap, and
  per-feature top-10 frequency. Intervals are 2.5-97.5 percentiles across folds,
  not population confidence intervals.
- Domain shares use `configs/feature_groups.yaml` and are computed per fold, then
  averaged. Example patients come from repeat 0 of `reports/stage5_oof.csv`: the
  highest-probability High-tier patient with a `{CAD}` set, and the `{both}`
  patient closest to p=0.5.

### Stability of feature importance

| model | mean pairwise Spearman [min, max] | mean top-10 Jaccard [min, max] |
|---|---:|---:|
| LogisticRegression | 0.887 [0.777, 0.964] | 0.618 [0.429, 1.000] |
| RandomForest | 0.938 [0.891, 0.974] | 0.734 [0.429, 1.000] |

The leading features are much more stable than these averages suggest. Six
LogReg features are in the top 10 in all 25 folds (typical chest pain, age, region
RWMA, hypertension, diabetes, T inversion), but TG (11 folds), FH (12), dyspnea
(7) and EF-TTE (14) move in and out. RandomForest has typical chest pain,
atypical pain, age, EF-TTE and region RWMA in all 25 folds and hypertension in 24,
but TG (13), BP (14), ESR (11), T inversion (9), diabetes (8) and dyspnea (1) are
unstable. Both models reorder the lower half of the ranking across repeats, hence
the minimum Jaccard of 0.429.

### Top features by mean |SHAP|

LogisticRegression (log-odds SHAP):

| rank | feature | domain | mean \|SHAP\| [95% interval] | top-10 folds |
|---:|---|---|---:|---:|
| 1 | Typical Chest Pain | Symptoms/exam | 0.548 [0.289, 0.911] | 25 |
| 2 | Age | Demographics | 0.301 [0.136, 0.585] | 25 |
| 3 | Region RWMA | Lab/echo | 0.249 [0.111, 0.476] | 25 |
| 4 | HTN | Demographics | 0.238 [0.120, 0.422] | 25 |
| 5 | DM | Demographics | 0.230 [0.115, 0.466] | 25 |
| 6 | Tinversion | ECG | 0.214 [0.097, 0.412] | 25 |
| 7 | TG | Lab/echo | 0.143 [0.046, 0.349] | 11 |
| 8 | FH | Demographics | 0.135 [0.023, 0.334] | 12 |
| 9 | Dyspnea | Symptoms/exam | 0.123 [0.030, 0.324] | 7 |
| 10 | EF-TTE | Lab/echo | 0.123 [0.055, 0.268] | 14 |

RandomForest (probability SHAP):

| rank | feature | domain | mean \|SHAP\| [95% interval] | top-10 folds |
|---:|---|---|---:|---:|
| 1 | Typical Chest Pain | Symptoms/exam | 0.070 [0.056, 0.084] | 25 |
| 2 | Atypical | Symptoms/exam | 0.069 [0.054, 0.088] | 25 |
| 3 | Age | Demographics | 0.033 [0.024, 0.045] | 25 |
| 4 | EF-TTE | Lab/echo | 0.032 [0.018, 0.046] | 25 |
| 5 | Region RWMA | Lab/echo | 0.024 [0.019, 0.030] | 25 |
| 6 | HTN | Demographics | 0.020 [0.014, 0.027] | 24 |
| 7 | Nonanginal | Symptoms/exam | 0.018 [0.013, 0.033] | 22 |
| 8 | FBS | Lab/echo | 0.018 [0.010, 0.026] | 22 |
| 9 | TG | Lab/echo | 0.016 [0.009, 0.024] | 13 |
| 10 | BP | Symptoms/exam | 0.015 [0.009, 0.022] | 14 |

### Domain share of total mean |SHAP|

| domain | features | LogReg share [95% interval] | RandomForest share [95% interval] |
|---|---:|---:|---:|
| Demographics | 17 | 30.0% [26.2, 35.4] | 20.1% [17.0, 23.0] |
| Symptoms/exam | 13 | 28.4% [24.5, 31.5] | 41.2% [38.2, 45.9] |
| ECG | 7 | 11.2% [9.8, 12.5] | 4.4% [3.0, 5.7] |
| Lab/echo | 17 | 30.5% [27.4, 36.1] | 34.4% [30.1, 38.1] |

Shares sum to 1 within each model and fold. LogReg is nearly even across
demographics, symptoms/exam and lab/echo, while RandomForest leans heavily on
symptoms/exam. ECG has only 7 features and a small share, but T inversion is a
top-10 LogReg feature. These are attribution shares, not ablation gains: the
domain-level result remains the Stage 2 ablation.

### Model agreement

The overall importance rankings have Spearman **0.792** and top-10 Jaccard
**0.429**. Six features are in both top-10 lists: typical chest pain (rank 1 in
both), age (2 and 3), region RWMA (3 and 5), hypertension (4 and 6), TG (7 and 9)
and EF-TTE (10 and 4). LogReg alone adds diabetes, T inversion, FH and dyspnea;
RandomForest alone adds atypical pain, non-anginal pain, FBS and BP. The models
therefore agree on the leading symptom, age, wall motion, hypertension and EF
signal, and disagree mainly on chest-pain granularity and metabolic features.

### Example patients

Both examples come from repeat 0. Row **1** is the highest-probability High-tier
patient with a `{CAD}` set (fold 4, calibrated p=1.000). LogReg is pushed up
mainly by region RWMA (+1.757), typical chest pain (+0.858), TG (+0.786) and T
inversion (+0.754) in log-odds; RandomForest by typical chest pain (+0.039),
region RWMA (+0.037) and atypical pain (+0.032) in probability. Row **43** is the
`{both}` patient closest to p=0.5 (fold 2, calibrated p=0.500). Its LogReg
contributions nearly cancel: typical chest pain -0.373 and K -0.209 against
region RWMA +0.197 and ST depression +0.160; RandomForest also has atypical pain
-0.091 against region RWMA +0.088. The top 8 contributions per patient and model
are in `reports/shap_examples.csv`; no other patient identifiers are reported.

### Sanity check

The top 10 are clinically plausible in both models. Typical chest pain is first
in both, with age, region RWMA, hypertension, diabetes, T inversion, EF-TTE,
dyspnea, lipids and family history appearing for LogReg; RandomForest adds the
other chest-pain categories, FBS and BP. No ID-like, constant, mostly-missing or
leak-like column appears anywhere among the 54 effective features; `Exertional CP`
is excluded because it is constant. Two cautions: chest-pain categories can have
opposite SHAP signs in different patients, and region RWMA is an echocardiographic
wall-motion abnormality that is close to disease severity, although it is not an
angiographic lesion label.

### 5-line plain-English summary

1. SHAP was computed on all 1,515 outer-test rows per model with exact additivity;
   the top-10 lists are clinically plausible, and no ID-like, constant or
   leak-like column is near the top.
2. LogReg rankings are moderately stable (mean pairwise Spearman 0.887, minimum
   0.777; mean top-10 Jaccard 0.618, minimum 0.429); RandomForest is more stable
   (Spearman 0.938, minimum 0.891; Jaccard 0.734), but its top-10 membership below
   the leading five still changes across repeats.
3. LogReg splits attribution almost evenly between demographics (30.0%),
   symptoms/exam (28.4%) and lab/echo (30.5%), with ECG at 11.2%; RandomForest is
   symptom-heavy (41.2%) and gives ECG only 4.4%.
4. The two models agree at Spearman 0.792 and share 6 of 14 top-10 features
   (typical chest pain, age, region RWMA, hypertension, TG, EF-TTE); they differ
   on diabetes/T inversion/family history/dyspnea vs atypical/non-anginal
   pain/FBS/BP.
5. **SHAP shows what the model uses, not what causes CAD.** LogReg values are
   log-odds and RandomForest values are probabilities, correlated features share
   credit, and the 25 folds are correlated, so the intervals are descriptive;
   example row ids 1 and 43 are illustrations, and external validation is still
   required.

### Outputs

| file | contents |
|---|---|
| `reports/stage5b_shap_stability.csv` | 108 rows: 2 models x 54 features, mean |SHAP|, fold interval, rank, top-10 frequency, pairwise stability |
| `reports/stage5b_domain_share.csv` | 8 rows: four domain shares with fold intervals per model |
| `reports/shap_examples.csv` | 32 rows: two patients x two models x top-8 contributions |
| `reports/figures/shap_importance.png` | two-panel top-15 importance with 95% fold intervals |
| `reports/figures/shap_stability.png` | per-fold top-10 rank heatmap and top-10 frequency |
| `reports/figures/shap_domain_share.png` | domain shares with 95% fold intervals |

Verification: 25 outer folds x 2 models = 50 fits; 1,515 outer-test rows explained
per model (3,030 in total); 54 original features after one-hot aggregation; SHAP
additivity maximum gap 1.8e-15; the ZAS checksum in `reports/versions.txt` is
unchanged.

Caveats: SHAP is an additive attribution of the fitted score, not a causal effect.
Correlated features can share or swap credit, and summing one-hot values before
taking absolute values can hide opposite category effects. LogReg and
RandomForest values live on different scales, so cross-model comparisons use ranks
and shares only. The 25 folds reuse the same 303 patients, so the 2.5-97.5
percentile intervals describe fold-to-fold variation rather than sampling
uncertainty. RandomForest `TreeExplainer` assumes feature independence, and the
interventional values can differ from conditional explanations when predictors
are correlated.

## Reproducibility

- **Fixed random seed: 42.** Stage 1 contains no stochastic step; Stages 2-5a use
  seed 42 for the outer/inner CV, every model, the bootstrap, the calibration
  splits, the conformal runs and the SHAP fold loop. Later stages must do the same.
- **Exact versions:** `reports/versions.txt` records Python, platform, the resolved
  version of every package in `requirements.txt`, and SHA-256 checksums of the raw
  and processed CSVs. Code + this file are enough to detect environment drift.
- **Raw data is immutable.** `src/data.py` refuses to overwrite `data/raw/*.csv`
  unless `--force` is passed. All cleaning is done in `src/audit.py` and written to
  `data/processed/`.
- **Official sources only.** Both datasets come from UCI static endpoints:
  - 411: `https://archive.ics.uci.edu/static/public/411/extention+of+z+alizadeh+sani+dataset.zip`
  - 45: `https://archive.ics.uci.edu/static/public/45/heart+disease.zip`
- **UCI 411 importer caveat (verified 2026-12-12):** `fetch_ucirepo(id=411)` fails
  with "exists in the repository, but is not available for import"; its metadata
  has 59 blank variable names and `data_url = null`. `src/data.py` probes the
  importer, prints the failure, and uses the official static zip (the published
  59-column sheet). The raw file is therefore the complete extension table.
- **Dependency locking:** `requirements.txt` is intentionally unpinned per the
  Stage 1 spec; the exact resolved versions are logged in `reports/versions.txt`.
  Before the modelling stages, freeze the working set
  (`uv pip freeze > requirements.lock.txt`) so results stay reproducible.

## Data notes (verified, deliberately not "fixed")

- ZAS: 0 missing values, 0 duplicate rows, 216 CAD / 87 normal (`Cath`).
  `Exertional CP` is constant 0. `Sex` contains the source typo `Fmale`.
- ZAS: one row (0-based index 93) has `LAD=Stenotic` but `Cath=Normal`; `Cath` is
  kept as the label because it matches the brief's 216/87. The audit lists the row.
- HD: per-site counts match the brief exactly (Cleveland 139/164, Hungarian
  106/188, Switzerland 115/8, VA 149/51). 509 disease / 411 normal overall.
- HD: `chol = 0` in all 123 Switzerland rows and 49 VA rows (172 total), and
  `trestbps = 0` in 1 VA row. These are implausible as true measurements and look
  like "not recorded". They are left unchanged in Stage 1 (the spec maps only `?`
  to NaN); Stage 4 maps `trestbps = 0` to missing inside its pipeline, and `chol`
  is not used by the shared feature set.
- HD: heavy missingness in `ca` (611/920), `thal` (486/920), `slope` (309/920);
  imputation + missingness indicators must be fitted inside training folds.
- HD: 2 duplicate feature rows within a site, 0 shared across sites. Statlog (UCI
  145) is a possible Cleveland duplicate and must not be used as independent
  validation (BRIEF Section 4).
# SIP-project
