# CARP - Trustworthy Multi-Domain Cardiac Risk Prediction

Implementation of the research brief in `BRIEF.md`, currently through **Stage 4**:
Stage 1 setup and audit, Stage 2 nested-CV domain ablation, Stage 3 leakage audit,
and Stage 4 cross-hospital testing with recalibration.

Main cohort: Z-Alizadeh Sani extension (UCI 411). External cohort: Heart Disease,
four sites (UCI 45). Task: CAD diagnosis, defined as >=50% angiographic narrowing.

## Layout

```
data/raw/            # untouched downloads (never edited)
data/processed/      # cleaned modelling tables
notebooks/           # exploratory work (stages 2+)
src/                 # data.py, audit.py, versions.py, run_stage1.py, cv.py, stage2.py, stage3.py, shared.py, stage4.py
configs/             # feature_groups.yaml
reports/             # audit.md, versions.txt, stage2_*, stage3_*, stage4_*, shared_features.md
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

## Reproducibility

- **Fixed random seed: 42.** Stage 1 contains no stochastic step; Stages 2-4 use
  seed 42 for the outer/inner CV, every model, the bootstrap and the
  recalibration splits. Later stages must do the same.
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
