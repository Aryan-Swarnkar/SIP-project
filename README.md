# CARP - Trustworthy Multi-Domain Cardiac Risk Prediction

Implementation of the research brief in `BRIEF.md`, through **Stage 6**:
Stage 1 setup and audit, Stage 2 nested-CV domain ablation, Stage 3 leakage
audit, Stage 4 cross-hospital testing with recalibration, Stage 5a
shared-feature direction checks, calibrated risk tiers and split-conformal
uncertainty, Stage 5b SHAP explanations with fold-stability checks, Stage 6a
patient explanations, Stage 6b AUC decomposition and leakage distance, Stage 6c
SHAP faithfulness and stability, Stage 6d added model families (SVM RBF,
LightGBM, four-domain stack), Stage 6e calibration/cost/tiers/uncertainty/
subgroups, Stage 6f EDA, recommendations, readiness documents, final demo
model, API and browser scorer, and Stage 6g additional Set-D model families
with nested CV, paired comparisons, calibration diagnostics and permutation
importance.

Main cohort: Z-Alizadeh Sani extension (UCI 411). External cohort: Heart Disease,
four sites (UCI 45). Task: CAD diagnosis, defined as >=50% angiographic narrowing.

## Layout

```
data/raw/            # untouched downloads (never edited)
data/processed/      # cleaned modelling tables
notebooks/           # exploratory work (stages 2+)
src/                 # data.py, audit.py, versions.py, run_stage1.py, cv.py, stage2.py, stage3.py, shared.py, stage4.py, stage5a.py, stage5b.py, stage6_common.py, explain.py, shap_cache.py, stage6b.py, stage6c.py, stage6d.py, stage6e.py, stage6f.py, recommend.py, final_model.py, stage6g.py
api/                 # FastAPI service (main.py: /health, /model-info, /predict)
models/              # final_logreg.joblib
configs/             # feature_groups.yaml, tiers.yaml, feature_bounds.json, recommendations.yaml, tiers_api.yaml
reports/             # audit.md, versions.txt, stage2_* ... stage6g_*, patient_explanations.csv, patient_explanation_factors.csv, patient_recommendations.csv, final_model_*, shap_examples.csv, shared_features.md, shared_feature_direction.csv, readiness checklists and model card
reports/figures/     # figures (stages 2-5)
figures/             # Stage 6 figures (shap_*, deletion_curve, shuffle_check, calibration_curves, eda_*, ...)
site/                # static report site (index.html, data.js, ...) and interactive demo (demo.html, demo.css, demo.js, score_model.js, model_params.*, demo_patients.js)
tests/               # Stage 6a-6g, final-model and API pytest coverage
requirements.txt
requirements.lock    # pinned environment (58 lines)
Dockerfile
.dockerignore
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

Pinned reproduction (the environment recorded in `reports/versions.txt`):

```bash
uv pip install --python .venv/Scripts/python.exe --requirement requirements.lock
```

Docker demo service (exports the final all-303 LogReg only; see Stage 6f):

```bash
docker build -t carp-demo .
docker run --rm -p 8000:8000 carp-demo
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

## Stage 6 - Patient explanations, decomposition, faithfulness, added models, calibration, decision support and demo

Stage 6 Parts A-F reuse the Stage 2 outer splits (`RepeatedStratifiedKFold`,
5 folds x 5 repeats, seed 42) and the same fold-local preprocessing contract:
every data-dependent step is fitted on training rows only. Shared helpers live
in `src/stage6_common.py`. Python 3.11; tests for each part are listed at the
end of its section. All numbers below are copied from the CSVs in `reports/`
and the figures are in `figures/` (root, not `reports/figures/`).

### Stage 6a - Patient-level explanations

Run: `.venv/Scripts/python.exe -m src.explain`. The SHAP cache is built with
`.venv/Scripts/python.exe -m src.shap_cache`; the cache splits each outer-train
fold 75/25 and refits only the 75% `fit_index` (`random_state=SEED+split_index`),
which reproduces the deployed Stage 5a model.

All 303 ZAS patients have a written explanation and ten ranked contributing
factors (five raising and five lowering the model output). The wording states
what drives the model output, never what causes disease.

| tier | patients | mean calibrated risk |
|---|---:|---:|
| Low | 34 | 0.0767 |
| Moderate | 45 | 0.2942 |
| High | 224 | 0.9200 |

- Overall mean calibrated risk: **0.7325**. Conformal sets: CAD only 213,
  both classes (uncertain) 60, Normal only 30. The 60 uncertain patients have
  mean risk 0.2941.
- Top contributing domain: symptoms/exam 146, demographics 75, lab/echo 66,
  ECG 16.
- `reports/patient_explanation_factors.csv` has 3,030 rows (303 x 10 factors:
  1,515 raising, 1,515 lowering) with feature, value, domain and SHAP value on
  the log-odds scale. Example sentences name the strongest raising and lowering
  factors and the top domain.
- SHAP additivity: `reports/stage6_shap_values.csv` (3,030 rows) and
  `reports/stage6_shap_folds.csv` (50 fold-model rows) rebuild with maximum
  additivity gap **0.0** across all folds and reproduce Stage 5a probabilities.

Figures: `figures/shap_beeswarm_logreg.png`, `figures/shap_beeswarm_rf.png`,
and `figures/shap_waterfall_low.png`, `shap_waterfall_high.png`,
`shap_waterfall_uncertain.png` (Low-tier low-risk, High-tier high-risk and an
uncertain patient from repeat 0).

**5-line plain-English summary**

1. Every one of the 303 patients has a model explanation, a tier, a conformal set and a sentence naming the features that moved the output most.
2. Mean calibrated risk is 73.3%; High-tier patients average 92.0% and Low-tier patients 7.7%.
3. Symptoms/exam is the largest-contribution domain for 146 patients, followed by demographics (75), lab/echo (66) and ECG (16).
4. Sixty patients have a conformal set containing both classes; these predictions are flagged uncertain rather than forced into one class.
5. The factors describe how this model computes its output; they are not evidence that a feature causes disease.

**What to check:** `tests/test_stage6a.py` recomputes that every patient is
explained, that risks/conformal sets match Stage 5a repeat 0, that tiers match
the 5-repeat mean and `configs/tiers.yaml`, that SHAP values add up to the raw
logit, that domain sums equal factor sums, that the top five factors have the
right sign and rank, that the wording is non-causal, that the JSON matches the
CSV, that the fold guard raises if `fit()` sees test rows (with a deliberate
leaky negative control), and that the export is deterministic across two runs.

Outputs: `reports/patient_explanations.csv`,
`reports/patient_explanation_factors.csv`, `site/patient_explanations.json`,
`reports/stage6_shap_values.csv`, `reports/stage6_shap_folds.csv`, five
figures above.

### Stage 6b - AUC decomposition, core4 repeat, leakage distance and within-site ceiling

Run: `.venv/Scripts/python.exe -m src.stage6b` (helpers: `--skip-figures`,
`--reuse-internal`). Core5 = age, sex, systolic BP, high-FBS and typical chest
pain; core5+STT adds the ST-T proxy. Core4 removes typical chest pain
(`core5` minus `typical_cp`). External targets are the four HD sites and pooled
HD (920 patients); Switzerland has only 8 normal patients and is marked
unreliable throughout.

**AUC decomposition (95% patient-bootstrap CI, 1,000 draws)**

| model | features | full internal AUC | core internal AUC | core external AUC | feature loss | shift loss |
|---|---|---:|---:|---:|---:|---:|
| LogReg | core5 | 0.918 [0.885, 0.947] | 0.883 [0.840, 0.919] | 0.670 [0.632, 0.706] | -0.035 [-0.062, -0.010] | -0.213 [-0.265, -0.160] |
| RandomForest | core5 | 0.914 [0.879, 0.945] | 0.874 [0.828, 0.913] | 0.687 [0.648, 0.721] | -0.040 [-0.067, -0.015] | -0.188 [-0.240, -0.133] |
| LogReg | core5+STT | 0.918 [0.885, 0.947] | 0.892 [0.850, 0.928] | 0.673 [0.637, 0.708] | -0.027 [-0.051, -0.003] | -0.218 [-0.268, -0.168] |
| RandomForest | core5+STT | 0.914 [0.879, 0.945] | 0.888 [0.849, 0.924] | 0.675 [0.638, 0.711] | -0.026 [-0.056, -0.001] | -0.213 [-0.264, -0.160] |

External core5+STT LogReg AUC by site: Cleveland 0.647 [0.586, 0.710],
Hungary 0.636 [0.571, 0.702], Switzerland 0.541 [0.261, 0.819] (unreliable),
VA 0.585 [0.496, 0.676], pooled HD 0.673 [0.637, 0.708]. Core5 LogReg: 0.639,
0.645, 0.575, 0.613, pooled 0.670.

**Core4 chest-pain repeat (paired AUC change vs core5, 1,000 draws; all CIs
include 0):** experiment A (ZAS-trained) LogReg site deltas range -0.013 to
+0.023; experiment B (leave-one-HD-site-out) LogReg deltas range -0.011 to
+0.012. Across both models the largest absolute delta is 0.047 (RandomForest,
experiment B, Switzerland); no interval excludes 0. Removing typical chest pain
did not clearly change AUC in either direction; the full 16-row table is
`reports/stage6b_core4_deltas.csv`.

**Within-site ceiling (within-HD CV AUC vs ZAS-trained AUC)**

| site | site-CV AUC | ZAS-trained AUC | difference [95% CI] |
|---|---:|---:|---:|
| Cleveland | 0.718 [0.662, 0.772] | 0.639 [0.579, 0.701] | +0.080 [0.014, 0.141] |
| Hungary | 0.665 [0.599, 0.729] | 0.645 [0.582, 0.710] | +0.021 [-0.022, 0.064] |
| Switzerland (unreliable) | 0.499 [0.330, 0.640] | 0.575 [0.280, 0.829] | -0.076 [-0.372, 0.237] |
| VA | 0.609 [0.517, 0.694] | 0.613 [0.522, 0.702] | -0.004 [-0.092, 0.091] |

**Leakage distance (nearest-row distance, 432-row wrong-SMOTE pool vs global
real; 1,000 patient bootstrap draws)**

| pipeline | median distance | 95% CI |
|---|---:|---:|
| correct fold fit | 5.233 | [5.099, 5.395] |
| correct global real | 5.225 | [5.092, 5.369] |
| correct global + within-fold SMOTE | 5.119 | [5.016, 5.287] |
| wrong SMOTE-first (all train) | 5.005 | [4.804, 5.153] |
| wrong SMOTE-first (real train) | 5.229 | [5.105, 5.369] |

Median differences: wrong-all minus correct-global **-0.0649** [-0.1011,
-0.0293]; within-fold SMOTE minus correct-global **-0.0171** [-0.0480,
-0.0002]; wrong-real minus correct-global 0.0000. Negative values mean the
SMOTE-first rows sit closer to the test rows than the correct pipeline's real
train rows do.

Figure: `figures/leak_distance.png`.

**5-line plain-English summary**

1. Moving from all 54 features to the five shared features costs about 0.03-0.04 internal AUC, but moving to another hospital costs about 0.19-0.22 AUC.
2. Cross-hospital AUC is roughly 0.67 for LogReg and RF core5 with or without STT; Switzerland's 0.575/0.541 and 0.499 ceiling rest on only 8 normal patients and are marked unreliable.
3. Dropping typical chest pain (core4 repeat) changes LogReg AUC by at most 0.023 (RF up to 0.047) and every interval includes zero, so the shared-feature ceiling is not just that one variable.
4. Within-HD cross-validation reaches 0.609-0.718 across the three reliable sites (Cleveland 0.718, Hungary 0.665, VA 0.609), against 0.613-0.645 for the ZAS-trained model, so the remaining gap is mostly cohort shift.
5. The leaky SMOTE-first pipeline puts synthetic rows measurably closer to test rows (median -0.065); within-fold SMOTE is much closer to the correct distance (-0.017).

**What to check:** `tests/test_stage6b.py` independently recomputes the
decomposition deltas, core4 pairing, ceiling differences and leak distances
from the saved row tables, checks row counts and finite values, checks the
fold-fit leakage guard and its deliberate leaky negative control, and verifies
two-run determinism. Outputs: `reports/stage6b_decomposition.csv`,
`stage6b_core4.csv`, `stage6b_core4_deltas.csv`, `stage6b_ceiling.csv`,
`stage6b_leak_distance.csv`, `stage6b_leak_distance_correct_rows.csv`,
`stage6b_leak_distance_leaky_rows.csv`, `stage6b_external_auc.csv`,
`stage6b_internal_oof.csv`, `stage6b_predictions.csv`, and
`figures/leak_distance.png`.

### Stage 6c - SHAP faithfulness and stability

Run: `.venv/Scripts/python.exe -m src.stage6c` (add `--reuse` to reuse saved
fold tables; the full first run takes tens of minutes). Deletion curves mask
top-k, least-k and random-k SHAP features at test time without retraining, so
they measure whether the explanation ranking points to features the fitted
model actually uses. Label shuffling refits the full pipeline on five shuffled
label vectors (5 shuffles x 25 folds = 125 refits per model).

**Deletion curve (mean AUC across 25 folds; 95% bootstrap CI at k=10)**

| model | k | top-k | random-k | least-k |
|---|---:|---:|---:|---:|
| LogReg | 1 | 0.870 | 0.919 | 0.921 |
| LogReg | 5 | 0.814 | 0.912 | 0.921 |
| LogReg | 10 | 0.759 [0.607, 0.909] | 0.903 [0.854, 0.962] | 0.921 [0.871, 0.978] |
| RandomForest | 1 | 0.900 | 0.913 | 0.915 |
| RandomForest | 5 | 0.741 | 0.906 | 0.914 |
| RandomForest | 10 | 0.642 [0.473, 0.844] | 0.895 [0.823, 0.961] | 0.915 [0.843, 0.979] |

At k=10, top-k minus random-k is **-0.143** for LogReg and **-0.254** for
RandomForest: deleting the high-SHAP features hurts more than deleting random
ones, while least-k deletion leaves AUC essentially unchanged.

**Label-shuffle negative control (125 refits per model)**

| model | mean shuffled AUC [95% CI] | mean Spearman vs real SHAP | mean top-10 overlap |
|---|---:|---:|---:|
| LogReg | 0.498 [0.303, 0.793] | 0.548 | 3.26 |
| RandomForest | 0.486 [0.279, 0.737] | 0.567 | 2.55 |

The shuffled-label AUCs include 0.5, but the two rank-similarity checks
**failed**: the project's threshold was mean Spearman < 0.5 and the observed
values are 0.548 and 0.567. These are kept as failed checks, not explained
away; shuffled-label feature rankings remain moderately correlated with the
real ranking even though discrimination is at chance.

**Agreement with other importance measures (25 folds)**

| model | comparison | mean Spearman [95% CI] |
|---|---|---:|
| LogReg | permutation importance | 0.361 [-0.122, 0.752] |
| LogReg | standardized coefficients | 0.867 [0.726, 0.936] |
| RandomForest | permutation importance | 0.443 [0.092, 0.750] |

**Cross-site SHAP stability (9 shared features):** all 10 pairwise site-ranking
comparisons in the table have Spearman 0.983 or 1.000 (five at 0.983, five at
1.000); the summary check records a mean of 0.9916. Rankings are computed on
each target site's rows, so the ZAS model's top-3 varies by target site:
age/typical_cp/sbp on Cleveland, age/sbp/stt on Hungary and Switzerland, and
stt/high_fbs/age on VA. The ZAS vs LOSO top-3 overlaps by 1-2 features, LOSO
pairwise overlaps by 2-3 features (for example Cleveland LOSO top-3 is sex,
age, high_fbs). One LOSO pair (Cleveland vs Switzerland) is 0.983 rather than
1.000; the other five LOSO pairwise comparisons are 1.000.

**Checks (`reports/stage6c_checks.csv`, 10 rows):** 8 passed, 2 failed:

| check | value | passed | note |
|---|---:|---|---|
| deletion_top_vs_random_logreg | -0.143160 | True | top 0.759; random 0.903; least 0.921 |
| shuffle_auc_contains_half_logreg | 0.498228 | True | mean 0.498 [0.303, 0.793] |
| shuffle_ranking_below_real_logreg | 0.547758 | **False** | mean Spearman 0.548 |
| agreement_logreg_permutation_importance | 0.361077 | True | mean Spearman 0.361 over 25 folds |
| agreement_logreg_standardized_coefficients | 0.866817 | True | mean Spearman 0.867 over 25 folds |
| deletion_top_vs_random_random_forest | -0.253668 | True | top 0.642; random 0.895; least 0.915 |
| shuffle_auc_contains_half_random_forest | 0.486417 | True | mean 0.486 [0.279, 0.737] |
| shuffle_ranking_below_real_random_forest | 0.566980 | **False** | mean Spearman 0.567 |
| agreement_random_forest_permutation_importance | 0.442773 | True | mean Spearman 0.443 over 25 folds |
| site_ranking_positive | 0.991596 | True | mean Spearman across LOSO comparisons |

Figures: `figures/deletion_curve.png`, `figures/shuffle_check.png`.

**5-line plain-English summary**

1. Masking the top SHAP features at test time drops LogReg AUC from 0.903 (random-k) to 0.759 at k=10 and RF from 0.895 to 0.642, so the explanation ranking tracks model behaviour.
2. Masking the least important features leaves AUC unchanged, as a faithful ranking should.
3. Shuffling labels sends AUC to about 0.5, but the two rank-similarity checks failed (Spearman 0.548 and 0.567 vs a <0.5 target), so the negative control is only partly clean.
4. LogReg SHAP agrees strongly with standardized coefficients (0.867) and only moderately with permutation importance (0.361); RF permutation agreement is 0.443.
5. The small 9-feature shared set gives very stable cross-site rankings (0.983-1.000), but that is a direction check over few features, not broad explanation stability.

**What to check:** `tests/test_stage6c.py` (6 tests passed) independently
recomputes deletion, shuffle and agreement summaries from the fold tables with
1e-6 tolerances, checks the site table shape, confirms all check values are
booleans with recorded numeric values, exercises the single-fold leak guard
plus a negative control, and checks two-run determinism. Outputs:
`reports/stage6c_deletion.csv`, `stage6c_deletion_folds.csv`,
`stage6c_shuffle.csv`, `stage6c_shuffle_folds.csv`,
`stage6c_importance_agreement.csv`, `stage6c_agreement_folds.csv`,
`stage6c_site_stability.csv`, `stage6c_checks.csv`, and the two figures.

### Stage 6d - Added model families (SVM RBF, LightGBM, four-domain stack)

Run: `.venv/Scripts/python.exe -m src.stage6d` (helper: `--skip-lightgbm`).
Six models were compared on identical Stage 2 folds: LogReg, RandomForest,
XGBoost, SVM (RBF), LightGBM and a four-domain stack. The pooled OOF tables
have 1,515 rows each (303 patients; 1,080 CAD / 435 normal); all groups are
reliable under the n>=30 rule. Every metric has a 95% patient-bootstrap CI
(1,000 draws).

**Pooled out-of-fold performance (95% CI)**

| model | ROC-AUC | PR-AUC | Accuracy | Recall |
|---|---:|---:|---:|---:|
| LogReg | 0.918 [0.885, 0.947] | 0.963 [0.941, 0.979] | 0.836 [0.801, 0.874] | 0.949 [0.924, 0.972] |
| RandomForest | 0.914 [0.879, 0.945] | 0.960 [0.937, 0.978] | 0.856 [0.817, 0.892] | 0.944 [0.916, 0.972] |
| XGBoost | 0.899 [0.860, 0.936] | 0.951 [0.923, 0.974] | 0.862 [0.828, 0.896] | 0.920 [0.887, 0.953] |
| SVM (RBF) | 0.921 [0.887, 0.950] | 0.965 [0.944, 0.981] | 0.863 [0.826, 0.898] | 0.911 [0.875, 0.945] |
| LightGBM | 0.901 [0.862, 0.935] | 0.951 [0.923, 0.973] | 0.861 [0.829, 0.894] | 0.919 [0.889, 0.950] |
| Four-domain stack | 0.906 [0.872, 0.936] | 0.958 [0.936, 0.975] | 0.839 [0.803, 0.873] | 0.940 [0.914, 0.963] |

| model | Precision | Specificity | F1 | Brier |
|---|---:|---:|---:|---:|
| LogReg | 0.842 [0.798, 0.882] | 0.556 [0.469, 0.639] | 0.892 [0.865, 0.920] | 0.113 [0.097, 0.131] |
| RandomForest | 0.866 [0.821, 0.906] | 0.637 [0.544, 0.723] | 0.903 [0.874, 0.930] | 0.115 [0.099, 0.133] |
| XGBoost | 0.890 [0.848, 0.925] | 0.717 [0.633, 0.791] | 0.905 [0.878, 0.929] | 0.108 [0.083, 0.132] |
| SVM (RBF) | 0.898 [0.856, 0.935] | 0.743 [0.655, 0.822] | 0.904 [0.877, 0.931] | 0.100 [0.078, 0.123] |
| LightGBM | 0.890 [0.849, 0.926] | 0.717 [0.634, 0.798] | 0.904 [0.878, 0.928] | 0.115 [0.087, 0.144] |
| Four-domain stack | 0.850 [0.806, 0.889] | 0.589 [0.500, 0.665] | 0.893 [0.865, 0.918] | 0.116 [0.098, 0.134] |

**Paired AUC differences vs LogReg (model minus LogReg, 1,000 shared patient
bootstrap draws)**

| model | difference [95% CI] | bootstrap p | Nadeau-Bengio mean diff | NB t | NB p | verdict |
|---|---:|---:|---:|---:|---:|---|
| RandomForest | -0.004 [-0.023, 0.014] | 0.581 | -0.0123 | -1.70 | 0.103 | no clear difference |
| XGBoost | -0.019 [-0.038, 0.0005] | 0.070 | -0.0237 | -2.63 | 0.0148 | no clear difference |
| SVM (RBF) | +0.003 [-0.007, 0.012] | 0.581 | -0.0067 | -1.62 | 0.119 | no clear difference |
| LightGBM | -0.017 [-0.041, 0.003] | 0.132 | -0.0236 | -2.62 | 0.0151 | no clear difference |
| Four-domain stack | -0.012 [-0.026, 0.0004] | 0.064 | -0.0172 | -2.91 | 0.0077 | no clear difference |

Every paired AUC difference CI contains 0, so under the pre-declared rule no
model is named a winner. SVM has the highest point AUC (0.9207 vs LogReg
0.9180), but the CI for the difference crosses zero. The Nadeau-Bengio test is
reported separately (three p-values <0.05) and does not override the paired CI
verdict.

**5-line plain-English summary**

1. SVM (RBF) has the highest point AUC (0.9207), but its paired difference from LogReg is +0.003 [-0.007, 0.012], so there is no clear winner.
2. Every one of the five new-vs-LogReg paired AUC CIs contains zero; point-estimate ordering alone is not evidence of a better model.
3. LightGBM and the four-domain stack land close to LogReg and XGBoost, while SVM trades a little sensitivity for the best specificity and Brier score among the six.
4. The Nadeau-Bengio test flags XGBoost, LightGBM and the stack at 0.05, but with the CI rule we still do not claim a difference.
5. These are repeated-CV comparisons on the same 303 ZAS patients, not external validation.

**What to check:** `tests/test_stage6d.py` recomputes pooled metrics and CIs,
paired bootstrap differences, Nadeau-Bengio values, OOF row/patient counts, and
runs the leak guard plus negative control and determinism check. Outputs:
`reports/stage6d_models.csv`, `stage6d_paired.csv`, `stage6d_fold_metrics.csv`,
`stage6d_oof.csv`, `stage6d_oof_svm.csv`, `stage6d_oof_lightgbm.csv`,
`stage6d_oof_stack.csv`.

### Stage 6e - Calibration, cost, honest tiers, risk intervals, site conformal and subgroups

Run: `.venv/Scripts/python.exe -m src.stage6e`.

**Calibration (repeat 0, 1,515 OOF rows; 95% patient-bootstrap CI from 500
draws where shown)**

| variant | slope [CI] | intercept | Brier [CI] | ECE equal-width | boundary share |
|---|---:|---:|---:|---:|---:|
| LogReg raw | 1.864 [1.488, 2.447] | -0.542 | 0.113 [0.097, 0.130] | 0.101 | 0.0% |
| RandomForest raw | 2.000 [1.633, 2.552] | -0.507 | 0.115 [0.099, 0.132] | 0.107 | 0.0% |
| XGBoost raw | 0.673 [0.548, 0.863] | 0.037 | 0.108 [0.083, 0.131] | 0.043 | 0.0% |
| LogReg fold-local isotonic (Stage 5a) | 0.213 [0.173, 0.280] | 0.338 | 0.108 [0.085, 0.130] | 0.052 | **57.8%** |
| LogReg cross-fitted isotonic | 0.801 [0.588, 1.082] | 0.075 | 0.100 [0.079, 0.120] | 0.033 | 11.9% |
| RandomForest cross-fitted isotonic | 0.808 [0.599, 1.101] | 0.090 | 0.107 [0.084, 0.130] | 0.035 | 13.7% |
| XGBoost cross-fitted isotonic | 0.823 [0.623, 1.100] | 0.095 | 0.110 [0.087, 0.133] | 0.028 | 14.0% |

The fold-local isotonic map saturates: **57.8%** of Stage 5a calibrated risks
are exactly 0 or 1, which drives its slope down to 0.213. Cross-fitted isotonic
removes most saturation (11.9-14.0% at the boundary) and gives a slope near 0.80
for all three models (0.801 for LogReg, CI includes 1). Both results are
reported; the poor fold-local slope is not hidden. ECE is also reported on
quantile bins in `stage6e_calibration.csv` (LogReg fold-local 0.047,
cross-fitted 0.030); reliability bins are in `stage6e_reliability.csv` (63 rows)
and `figures/calibration_curves.png`.

**Confusion rates at threshold 0.5 (1,000 bootstrap draws):** sensitivity 0.931
[0.896, 0.962], specificity 0.759 [0.663, 0.843], PPV 0.905 [0.864, 0.941],
NPV 0.815 [0.725, 0.897], accuracy 0.881 [0.845, 0.914], FPR 0.241, FNR 0.069
(`figures/confusion_matrix.png`).

**Cost-sensitive threshold:** with false negatives costing 5x false positives,
the expected cost at threshold 0.5 is 0.317 per patient and the cost-optimal
threshold is **0.0663** at **0.224** per patient (sensitivity 0.995, specificity
0.276). Over 1,000 bootstrap resamples the optimal threshold's 95% interval is
[0.0663, 0.3861] and 99.6% of draws stay below 0.5. Choosing the threshold
honestly inside each outer fold (4/5 train, 1/5 test) gives expected cost
**0.287** [0.205, 0.383] per patient (`figures/cost_threshold.png`).

**Honest rotating tiers (cutoffs selected on 4/5, applied to the held-out 1/5;
303 held-out predictions):**

| tier | n | observed CAD rate [95% Wilson CI] | mean predicted | honest Low NPV |
|---|---:|---:|---:|---:|
| Low | 44 | 0.159 [0.079, 0.294] | 0.077 | 0.841 [0.706, 0.921] |
| Moderate | 34 | 0.235 [0.124, 0.400] | 0.305 | — |
| High | 225 | 0.893 [0.846, 0.927] | 0.906 | — |

For comparison, the in-sample tiers are Low 34 (0.088), Moderate 45 (0.244),
High 224 (0.902). The honest Low tier is larger (44), and its Low-tier NPV is
84.1%, not a guarantee. Tier rates are descriptive bands without source CIs;
the Wilson intervals above and the conformal table are the uncertainty
summaries (`figures/honest_tiers.png`).

**200-bootstrap risk intervals:** mean 95% interval width is **0.354** overall
[0.321, 0.386] — Low 0.409, Moderate 0.652, High 0.286. The point estimate lies
inside the interval for 100% of patients (303 rows in `stage6e_intervals.csv`),
and 25.1% are flagged wide (`figures/risk_intervals.png`).

**Site conformal coverage before/after local calibration (primary core5+STT;
coverage [95% CI]):**

| site | before local | after 20% local (200 repeats) | core5 before | core5 after |
|---|---:|---:|---:|---:|
| Cleveland | 0.901 [0.862, 0.930] | 0.921 [0.815, 1.000] | 0.871 | 0.918 |
| Hungary | 0.952 [0.922, 0.971] | 0.936 [0.839, 1.000] | 0.891 | 0.930 |
| Switzerland (unreliable) | 0.976 [0.931, 0.992] | 0.969 [0.879, 1.000] | 0.813 | 0.973 |
| VA | 0.890 [0.839, 0.926] | 0.931 [0.831, 1.000] | 0.940 | 0.929 |

Primary q_hat is 0.659815 for core5+STT and 0.704120 for core5
(`figures/conformal_site.png`). After-local intervals are wide (n=99-243 per
site) and Switzerland remains unreliable.

**Subgroups (reliability rule: flagged when n<30 or fewer than 30 in either
class; this is conservative):**

| group | n | AUC [95% CI] | sensitivity | specificity | Brier | reliable |
|---|---:|---:|---:|---:|---:|---|
| Female | 127 | 0.963 [0.928, 0.989] | 0.953 | 0.780 | 0.077 | yes |
| Male | 176 | 0.900 [0.846, 0.951] | 0.915 | 0.739 | 0.106 | yes |
| Age 50-60 | 116 | 0.957 [0.919, 0.988] | 0.921 | 0.900 | 0.075 | yes |
| Age <50 | 58 | 0.911 [0.830, 0.975] | 0.828 | 0.862 | 0.122 | **no** (29 normals) |
| Age >60 | 129 | 0.837 [0.728, 0.926] | 0.964 | 0.278 | 0.099 | **no** (18 normals) |

Full subgroup calibration slope and conformal coverage columns are in
`stage6e_subgroups.csv` (`figures/subgroups.png`).

**5-line plain-English summary**

1. Fold-local isotonic calibration is saturated for 57.8% of risks (exactly 0 or 1), which produces a very low calibration slope (0.213); cross-fitted isotonic is much better behaved (slope 0.801, 11.9% saturated).
2. At a 0.5 threshold, sensitivity is 93.1% and specificity 75.9%; a 5:1 FN:FP cost rule would lower the threshold to 0.066, trading specificity down to 27.6% for a lower expected cost.
3. Honest rotating tiers put 44 patients in Low (15.9% CAD, NPV 84.1%), 34 in Moderate (23.5%) and 225 in High (89.3%); Low risk does not exclude disease.
4. The 200-bootstrap risk intervals average 0.354 wide and are widest for Moderate patients; site conformal coverage before local calibration is 0.890-0.976 (Switzerland unreliable) and 0.921-0.969 after 20% local calibration.
5. Sex and age 50-60 subgroups have at least 30 normals and are reliable here; age <50 (29 normals) and >60 (18 normals) are flagged unreliable, and >60 has especially low specificity (0.278).

**What to check:** `tests/test_stage6e.py` recomputes calibration metrics,
confusion rates, the cost threshold, honest tiers, interval summaries,
conformal coverage and subgroup metrics, verifies the reliability flags, runs
the leak guard and negative control, and checks two-run determinism. Outputs:
`reports/stage6e_calibration.csv`, `stage6e_reliability.csv`,
`stage6e_confusion_rates.csv`, `stage6e_cost_threshold.csv`,
`stage6e_cost_stability.csv`, `stage6e_cost_honest.csv`,
`stage6e_tier_folds.csv`, `stage6e_honest_tiers.csv`,
`stage6e_intervals.csv`, `stage6e_interval_summary.csv`,
`stage6e_conformal_site.csv`, `stage6e_subgroups.csv`, and the six figures
listed above plus `subgroups.png`.

### Stage 6f - EDA, recommendations, readiness, final model, API and demo site

Run: `.venv/Scripts/python.exe -m src.stage6f`,
`.venv/Scripts/python.exe -m src.recommend`,
`.venv/Scripts/python.exe -m src.final_model`,
`.venv/Scripts/python.exe site/build_data.py`.
API: `uvicorn api.main:app --host 0.0.0.0 --port 8000` (or the Docker image
described below).

**EDA.** Class balance: ZAS 303 (216 CAD / 87 normal, prevalence 0.7129); HD
Cleveland 303 (139/164, 0.4587), Hungarian 294 (106/188, 0.3605), Switzerland
123 (115/8, 0.9350), VA 200 (149/51, 0.7450), pooled 920 (509/411, 0.5533).
Eighteen of 34 numeric features have |skew| > 1; the highest are EX-Smoker
5.25, Edema 4.74, ST Elevation 4.34, Q Wave 4.02, TG 3.78, PLT 2.59, FBS 2.28,
FH 1.88. `configs/feature_bounds.json` records 55 features (54 used; Exertional
CP is constant and dropped in-pipeline) with min/max and categorical choices
from the training data for API/demo validation. Figures:
`figures/eda_class_balance.png`, `eda_correlation.png`,
`eda_distributions.png`, `eda_skew.png`.

**Recommendation engine.** `configs/recommendations.yaml` defines tier, domain
and uncertain prompts with forbidden drug/procedure/treatment terms;
`src/recommend.py` produces 969 long suggestion rows for 303 patients (every
patient gets 2 tier prompts + 1 domain prompt, plus an uncertainty prompt for
the 60 uncertain patients). Coverage is 100% in every tier (High 224 = 73.9% of
all patients, Moderate 45 = 14.9%, Low 34 = 11.2%). Lint: all 11 configured
prompts pass; the deliberate negative control "Start aspirin 75 mg daily." fails
as intended (`aspirin`, `start`), giving 12 lint rows in total. This is offline
decision support only; no clinical outcome impact was tested.

**Final demo model.** `src/final_model.py` fits LogReg on all 303 ZAS rows with
54 effective features; the selected `C=0.1` comes from inner 3-fold stratified
CV. The pipeline drops the constant column, fixes the `Fmale` sex spelling
inside the transformer, median/mode-imputes, scales numeric features and
one-hot encodes categorical features. The isotonic map is fitted on the
cross-fitted Stage 5a OOF raw probabilities (mean over 5 repeats), the conformal
q_hat is fitted on the same OOF raw probabilities at alpha=0.10, and the risk
intervals use 200 bootstrap coefficient vectors with the preprocessing held
fixed (preprocessing uncertainty is not included).

| item | value |
|---|---:|
| selected C | 0.1 |
| OOF calibrated AUC | 0.9330 |
| conformal q_hat (alpha 0.10) | 0.5692918 |
| OOF conformal coverage | 0.9076 |
| Low tier | n=5, rate 0.0%, cutoff < 0.065789 |
| Moderate tier | n=98, rate 26.5% |
| High tier | n=200, rate 95.0%, cutoff >= 0.660985 |

The Low tier has only **5** patients on the final model's OOF risks, below the
30-patient reliability floor: treat it as descriptive, not validated. These
tier cutoffs differ from `configs/tiers.yaml` (Stage 5a fold-local model) and
are stored separately in `configs/tiers_api.yaml`. Cross-hospital Stage 6b
reference: core5+STT pooled-HD AUC 0.673 [0.637, 0.708].

Exports: `site/model_params.json` (coefficients, preprocessing stats, isotonic
knots, 200 bootstrap coefficient vectors, bounds, tier cutoffs, conformal
q_hat, labels and domain map), `site/model_params.js`,
`site/demo_patients.js` (three fixed example patients from rows 24, 25, 27),
`configs/tiers_api.yaml`, `models/final_logreg.joblib`,
`reports/final_model_patients.json`, `reports/final_model_parity.csv` (20
patients) and `reports/final_model_checks.csv`.

**Parity (20 patients, tolerance 1e-6; observed max gaps):**

| check | max gap | passed |
|---|---:|---|
| exported Python vs pipeline raw | 0.0 | True |
| exported Python vs pipeline calibrated | 0.0 | True |
| JavaScript vs Python calibrated | 0.0 | True |
| JavaScript vs Python contributions | < 1e-12 | True |

**API (`api/main.py`, FastAPI):**

- `GET /health` -> status, model, disclaimer.
- `GET /model-info` -> model, feature set, `best_c`, Stage 2 `cv_metrics`,
  `oof_auc_calibrated`, `external_core5_stt_auc`, conformal settings, OOF
  coverage, tier cutoffs, 55 feature bounds, disclaimer and method notes.
- `POST /predict` with `{"features": {...}}` returns calibrated `risk`,
  `risk_pct`, `raw_probability`, `tier`, `conformal_set`, `uncertain`,
  `interval {low, high, level, method}`, `raising_factors` and
  `lowering_factors` (top 5 each), `domain_contributions`, `top_domain`,
  rule-based `suggestions` (never drug orders), missing-feature count/list and
  the disclaimer. Missing features are median/mode imputed and counted; `Sex:
  "Fmale"` is accepted as an alias and scored identically to `Female`; unknown
  features, non-finite/non-numeric numeric values, booleans, invalid
  categories and out-of-bounds values are rejected with HTTP 422. The interval
  uses 200 bootstrap coefficient vectors through the final isotonic map; the
  conformal set uses the raw probability (matching Stage 5a) while risk is
  calibrated.

**Browser demo.** `site/demo.html` (linked from the index nav and mobile menu),
`site/demo.css`, `site/demo.js`, `site/score_model.js` (pure arithmetic shared
with Node parity tests, including linear SHAP-style contributions) and
`site/demo_patients.js`. It renders 54 inputs (34 numeric sliders + number
fields, 20 categorical selects grouped by domain), calibrated risk %, tier
chip, 95% interval bar, conformal set, raw probability, imputed-input count,
top-5 raising/lowering contributions, domain contribution bars and the example
patients. Out-of-bounds inputs show an error and suppress the score; Exertional
CP is noted as dropped. Browser QA (Playwright Chromium, file://) at 1440px and
390px: no page or console errors, no horizontal overflow, 34 ranges and 20
selects, example patient switches correctly, and Age 999 is rejected with
"No score: an input is outside the observed range." The page carries the
research-prototype disclaimer.

**Readiness documents:** `reports/tripod_ai_checklist.md` (TRIPOD+AI
self-assessment), `reports/probast.md` (PROBAST risk-of-bias domains),
`reports/reforms_leakage.md` (leakage checklist mapped to code and tests), and
`reports/model_card.md` (intended use, data, metrics, limits, ethics,
maintenance). The project has no prospective clinical-utility study, no
clinician survey, no patient/public involvement, and no external prospective
validation of the final all-data model; these are stated gaps in the documents.

**Reproducibility and packaging:** `requirements.txt` adds LightGBM, FastAPI,
uvicorn and httpx (plus interpret for Stage 6g); `requirements.lock` pins 58
lines (56 base packages plus interpret and interpret-core) from the working
environment; `Dockerfile` uses `python:3.11-slim`, installs `libgomp1`, serves
`api.main:app` on port 8000 with a healthcheck, and `.dockerignore` excludes
tests, reports, figures, models, raw/processed data and browser-only site
assets. `tests/test_final_model.py` and `tests/test_api.py` (16 tests passed
together) cover parity (including JS contributions), API endpoints, missing
features, the `Fmale` alias, bounds/type rejection, disclaimers, independent
recomputation of OOF calibration/tiers/conformal, the fold-search leak guard
with a negative control, and the Stage 2/Stage 4 numeric anchors.
`tests/test_stage6f.py` and `tests/test_recommend.py` cover the EDA tables,
bounds, recommendation coverage, text lint (including the aspirin negative
control) and determinism.

**5-line plain-English summary**

1. ZAS prevalence (71.3%) is much higher than most HD sites (36.1-74.5%), and Switzerland has only 8 normal patients (93.5% CAD); 18 of 34 numeric features are strongly skewed.
2. The rule-based recommendation engine generated 969 prompts for 303 patients, with no drug or treatment wording in the configured text; the aspirin negative control failed lint as intended.
3. The final all-data LogReg uses C=0.1 and achieves 0.933 calibrated OOF AUC with 0.5693 conformal q_hat; the exported Python and JavaScript scorers agree to 0.0 on 20 patients.
4. The final model's Low tier has only 5 patients (0% CAD), so the tier table must be read as descriptive; the API and browser demo make the same numbers visible, with bounds rejection and a clear research-prototype disclaimer.
5. Docker, pinned requirements, a model card, TRIPOD+AI/PROBAST/REFORMS checklists and pytest coverage are included; what is still missing is prospective clinical validation, clinician review and patient involvement.

**What to check:** run `pytest tests -q` (all Stage 1-6 tests), inspect
`reports/final_model_checks.csv` (4/4 passed) and
`reports/final_model_parity.csv` (20 rows, all gaps 0), confirm
`site/model_params.json` was regenerated after the final fit, and re-run the
browser QA on `site/demo.html` at 1440px and 390px.

Stage 6 outputs (new files): `reports/patient_explanations.csv`,
`patient_explanation_factors.csv`, `patient_recommendations.csv`,
`stage6_shap_values.csv`, `stage6_shap_folds.csv`, `stage6b_*`,
`stage6c_*`, `stage6d_*`, `stage6e_*`, `stage6f_*`, `final_model_checks.csv`,
`final_model_parity.csv`, `final_model_patients.json`,
`tripod_ai_checklist.md`, `probast.md`, `reforms_leakage.md`, `model_card.md`,
`stage6_final_report.md`; `configs/feature_bounds.json`,
`configs/recommendations.yaml`, `configs/tiers_api.yaml`;
`figures/` Stage 6 figures; `models/final_logreg.joblib`;
`site/patient_explanations.json`, `patient_recommendations.json`,
`model_params.json`, `model_params.js`, `demo_patients.js`, `score_model.js`,
`demo.html`, `demo.css`, `demo.js`; `api/main.py`; `Dockerfile`,
`.dockerignore`, `requirements.lock`; `tests/test_stage6a.py`,
`test_stage6b.py`, `test_stage6c.py`, `test_stage6d.py`, `test_stage6e.py`,
`test_stage6f.py`, `test_recommend.py`, `test_final_model.py`, `test_api.py`.

<!-- STAGE6G_START -->
## Stage 6g - Additional model families (Set D, nested CV)

Run: `.venv/Scripts/python.exe -m src.stage6g` (helpers: `--reports-only`, `--importance-only`, `--write-readme`).

### Protocol

- Feature set: Set D across all four domains; 54 effective features after the in-pipeline `Exertional CP` drop (one-hot columns are aggregated back to the original features for importance). The pooled OOF table has 1515 rows per model (303 unique patients), 1080 event rows and 435 normal rows; prevalence is 0.712871.
- Outer CV: the same 5x5 repeated stratified splits (25 outer folds, seed 42); inner 3-fold `StratifiedKFold(shuffle=True, random_state=42)` with `GridSearchCV(scoring="roc_auc")` on outer training rows only. Drop-constant, sex-typo fix, imputation, one-hot encoding and scaling (for kNN, MLP and Elastic-net) all live inside the sklearn Pipeline; `n_jobs=1`.
- Models (12 total): LogReg (`logreg`); RandomForest (`random_forest`); XGBoost (`xgboost`); SVM (RBF) (`svm`); LightGBM (`lightgbm`); Four-domain stack (`stack`); kNN (`knn`); GaussianNB (`gnb`); MLP spec v1 (early_stopping=True fixed) (`mlp`); MLP v2 (early stopping tuned in inner CV) (`mlp_v2`); Elastic-net LogReg (`elasticnet`); EBM (`ebm`).
- Model selection note: mlp_v2 was added after seeing mlp v1, and both are reported side by side: `MLP spec v1 (early_stopping=True fixed)` and `MLP v2 (early stopping tuned in inner CV)`.
- Tuning note: inner CV tuned on ROC-AUC, so calibration quality was not optimised; Brier and calibration tables are descriptive, and the paired Brier comparisons are labelled secondary, exploratory (pre-declared).
- Comparison protocol: paired differences use shared patient bootstrap draws (1,000-draw percentile CIs; 10,000-draw p-values with floor 2/(n+1) = 0.0002, displayed as `< 0.0002 (floor 2/(n+1))`). Holm adjustment is applied separately within each comparison table. No model is named a winner when a paired-difference interval contains zero.

### Pooled out-of-fold performance

| model | ROC-AUC [95% CI] | PR-AUC [95% CI] | Accuracy | Recall | Specificity | F1 | Brier [95% CI] |
|---|---|---|---|---|---|---|---|
| LogReg | 0.918 [0.885, 0.947] | 0.963 [0.941, 0.979] | 0.836 | 0.949 | 0.556 | 0.892 | 0.113 [0.097, 0.131] |
| RandomForest | 0.914 [0.879, 0.945] | 0.960 [0.937, 0.978] | 0.856 | 0.944 | 0.637 | 0.903 | 0.115 [0.099, 0.133] |
| XGBoost | 0.899 [0.860, 0.936] | 0.951 [0.923, 0.974] | 0.862 | 0.920 | 0.717 | 0.905 | 0.108 [0.083, 0.132] |
| SVM (RBF) | 0.921 [0.887, 0.950] | 0.965 [0.944, 0.981] | 0.863 | 0.911 | 0.743 | 0.904 | 0.100 [0.078, 0.123] |
| LightGBM | 0.901 [0.862, 0.935] | 0.951 [0.923, 0.973] | 0.861 | 0.919 | 0.717 | 0.904 | 0.115 [0.087, 0.144] |
| Four-domain stack | 0.906 [0.872, 0.936] | 0.958 [0.936, 0.975] | 0.839 | 0.940 | 0.589 | 0.893 | 0.116 [0.098, 0.134] |
| kNN | 0.895 [0.857, 0.929] | 0.955 [0.934, 0.973] | 0.848 | 0.914 | 0.683 | 0.895 | 0.128 [0.112, 0.144] |
| GaussianNB | 0.821 [0.774, 0.864] | 0.907 [0.868, 0.941] | 0.720 | 0.664 | 0.860 | 0.772 | 0.253 [0.212, 0.294] |
| MLP spec v1 (early_stopping=True fixed) | 0.668 [0.622, 0.714] | 0.826 [0.775, 0.871] | 0.717 | 0.905 | 0.253 | 0.820 | 0.194 [0.180, 0.210] |
| MLP v2 (early stopping tuned in inner CV) | 0.913 [0.878, 0.940] | 0.962 [0.940, 0.978] | 0.846 | 0.896 | 0.722 | 0.893 | 0.124 [0.097, 0.155] |
| Elastic-net LogReg | 0.929 [0.898, 0.954] | 0.970 [0.952, 0.984] | 0.869 | 0.932 | 0.713 | 0.910 | 0.098 [0.081, 0.117] |
| EBM | 0.912 [0.878, 0.941] | 0.960 [0.940, 0.977] | 0.866 | 0.927 | 0.715 | 0.908 | 0.103 [0.080, 0.126] |

Highest point-estimate ROC-AUC is Elastic-net LogReg at 0.929 [0.898, 0.954], but ranking by point estimate alone is not a comparison; see the paired table below.

### Paired AUC comparisons vs LogReg

Each difference is model minus LogReg on identical outer folds. Raw p is shown with the exact floor wording; the Holm column is adjusted across this table only, and the Nadeau-Bengio p is included for reference.

| model | AUC difference [95% CI] | p (raw) | Holm p | Nadeau-Bengio p | verdict after Holm |
|---|---|---|---|---|---|
| RandomForest | -0.004 [-0.023, 0.014] | 0.6153 | 1 | 0.1027 | no clear difference |
| XGBoost | -0.019 [-0.038, 0.000] | 0.07179 | 0.5025 | 0.01481 | no clear difference |
| SVM (RBF) | 0.003 [-0.007, 0.012] | 0.5741 | 1 | 0.1193 | no clear difference |
| LightGBM | -0.017 [-0.041, 0.003] | 0.1358 | 0.6789 | 0.01511 | no clear difference |
| Four-domain stack | -0.012 [-0.026, 0.000] | 0.07759 | 0.5025 | 0.007738 | no clear difference |
| kNN | -0.023 [-0.041, -0.006] | 0.006799 | 0.06119 | 4.961e-06 | no clear difference |
| GaussianNB | -0.097 [-0.141, -0.057] | 0.0002 | 0.0022 | 8.835e-06 | lower than LogReg |
| MLP spec v1 (early_stopping=True fixed) | -0.250 [-0.296, -0.205] | 0.0002 | 0.0022 | 1.7e-08 | lower than LogReg |
| MLP v2 (early stopping tuned in inner CV) | -0.006 [-0.020, 0.008] | 0.4222 | 1 | 0.09131 | no clear difference |
| Elastic-net LogReg | 0.011 [-0.001, 0.022] | 0.05399 | 0.432 | 0.6463 | no clear difference |
| EBM | -0.006 [-0.025, 0.010] | 0.487 | 1 | 0.06126 | no clear difference |

Against LogReg, 3 of 11 raw paired AUC CIs exclude zero and 2 remain clear after Holm adjustment.

- GaussianNB: lower than LogReg (difference -0.097 [-0.141, -0.057], Holm p 0.0022).
- MLP spec v1 (early_stopping=True fixed): lower than LogReg (difference -0.250 [-0.296, -0.205], Holm p 0.0022).

### Exploratory all-pairs comparisons

Across the 66 pairwise AUC comparisons over all 12 models, 22 survive Holm adjustment at 0.05. This table is exploratory, not confirmatory.

Top-3 by point-estimate AUC (Elastic-net LogReg, SVM (RBF), LogReg) round robin:

| pair | difference [95% CI] | Holm p | verdict after Holm |
|---|---|---|---|
| LogReg minus SVM (RBF) | -0.003 [-0.012, 0.007] | 1 | no clear difference |
| LogReg minus Elastic-net LogReg | -0.011 [-0.022, 0.001] | 1 | no clear difference |
| SVM (RBF) minus Elastic-net LogReg | -0.008 [-0.021, 0.004] | 1 | no clear difference |

None of the top-3 point-estimate round-robin pairs is clear after Holm adjustment; point-estimate ordering is not a comparison.

### Brier comparisons (secondary, exploratory)

Status in the CSV: `secondary, exploratory (pre-declared)`. Negative differences favor the model. No-skill Brier = prevalence * (1 - prevalence) = 0.712871 * (1 - 0.712871) = 0.204686.

| model | Brier [95% CI] | difference vs LogReg [95% CI] | p (raw) | Holm p | verdict after Holm |
|---|---|---|---|---|---|
| RandomForest | 0.115 [0.099, 0.133] | 0.002 [-0.005, 0.009] | 0.5969 | 1 | no clear difference |
| XGBoost | 0.108 [0.083, 0.132] | -0.006 [-0.021, 0.010] | 0.4634 | 1 | no clear difference |
| SVM (RBF) | 0.100 [0.078, 0.123] | -0.013 [-0.025, -0.002] | 0.0342 | 0.2394 | no clear difference |
| LightGBM | 0.115 [0.087, 0.144] | 0.001 [-0.017, 0.020] | 0.9015 | 1 | no clear difference |
| Four-domain stack | 0.116 [0.098, 0.134] | 0.002 [-0.003, 0.008] | 0.4794 | 1 | no clear difference |
| kNN | 0.128 [0.112, 0.144] | 0.015 [0.006, 0.023] | 0.0002 | 0.0022 | higher Brier than LogReg |
| GaussianNB | 0.253 [0.212, 0.294] | 0.140 [0.098, 0.179] | 0.0002 | 0.0022 | higher Brier than LogReg |
| MLP spec v1 (early_stopping=True fixed) | 0.194 [0.180, 0.210] | 0.081 [0.067, 0.094] | 0.0002 | 0.0022 | higher Brier than LogReg |
| MLP v2 (early stopping tuned in inner CV) | 0.124 [0.097, 0.155] | 0.011 [-0.007, 0.030] | 0.2768 | 1 | no clear difference |
| Elastic-net LogReg | 0.098 [0.081, 0.117] | -0.015 [-0.022, -0.009] | 0.0002 | 0.0022 | lower Brier than LogReg |
| EBM | 0.103 [0.080, 0.126] | -0.011 [-0.023, 0.002] | 0.1182 | 0.7091 | no clear difference |

Brier vs LogReg: 5 of 11 raw CIs exclude zero and 4 remain clear after Holm adjustment.

### Calibration (descriptive)

Brier, calibration slope/intercept, 10-bin ECE and saturation rate use pooled OOF probabilities. Saturation rate is the share of OOF probabilities below 0.01 or above 0.99. Calibration was not an inner-CV objective; these columns and the reliability bins are descriptive.

| model | Brier [95% CI] | slope | intercept | ECE 10-bin [95% CI] | saturation rate |
|---|---|---|---|---|---|
| LogReg | 0.113 [0.097, 0.131] | 1.864 | -0.542 | 0.101 [0.080, 0.137] | 0.053 |
| RandomForest | 0.115 [0.099, 0.133] | 2.000 | -0.507 | 0.107 [0.080, 0.139] | 0.000 |
| XGBoost | 0.108 [0.083, 0.132] | 0.673 | 0.037 | 0.043 [0.029, 0.080] | 0.291 |
| SVM (RBF) | 0.100 [0.078, 0.123] | 0.958 | 0.207 | 0.038 [0.030, 0.072] | 0.057 |
| LightGBM | 0.115 [0.087, 0.144] | 0.398 | 0.064 | 0.088 [0.060, 0.123] | 0.581 |
| Four-domain stack | 0.116 [0.098, 0.134] | 1.707 | -0.404 | 0.076 [0.057, 0.110] | 0.000 |
| kNN | 0.128 [0.112, 0.144] | 1.972 | 0.014 | 0.114 [0.083, 0.149] | 0.018 |
| GaussianNB | 0.253 [0.212, 0.294] | 0.141 | 1.206 | 0.255 [0.212, 0.298] | 0.708 |
| MLP spec v1 (early_stopping=True fixed) | 0.194 [0.180, 0.210] | 1.022 | 0.336 | 0.070 [0.037, 0.119] | 0.000 |
| MLP v2 (early stopping tuned in inner CV) | 0.124 [0.097, 0.155] | 0.364 | 0.181 | 0.103 [0.077, 0.139] | 0.626 |
| Elastic-net LogReg | 0.098 [0.081, 0.117] | 1.509 | -0.219 | 0.062 [0.044, 0.094] | 0.050 |
| EBM | 0.103 [0.080, 0.126] | 0.863 | -0.043 | 0.031 [0.023, 0.063] | 0.208 |

Figures: `figures/stage6g_calibration.png` (reliability curves with the no-skill Brier reference) and `figures/stage6g_auc_forest.png` (point-estimate AUCs with 95% CIs).

### Permutation importance (outer folds)

Models: 5 (Elastic-net LogReg, kNN, SVM (RBF), MLP v2 (early stopping tuned in inner CV), GaussianNB). On each outer fold, the tuned model is fitted on outer training rows only and `sklearn.inspection.permutation_importance` scores outer test rows with `scoring="roc_auc"`, `n_repeats=5`, `random_state=42` and `n_jobs=1`. One-hot column decreases are summed back to the 54 original features. Values are mean ROC-AUC decrease; intervals are 2.5-97.5 percentiles across the 25 folds; rank 1 is largest mean AUC decrease; top-10 folds counts folds where the feature is in that fold's top 10.

Top 5 features per model:

| model | rank | feature | domain | mean AUC decrease [fold interval] | top-10 folds |
|---|---|---|---|---|---|
| Elastic-net LogReg | 1 | Typical Chest Pain | symptoms_exam | 0.1377 [0.0804, 0.1802] | 25 |
| Elastic-net LogReg | 2 | Age | demographics | 0.0365 [0.0050, 0.0574] | 24 |
| Elastic-net LogReg | 3 | Region RWMA | lab_echo | 0.0274 [0.0085, 0.0466] | 25 |
| Elastic-net LogReg | 4 | Tinversion | ecg | 0.0128 [-0.0067, 0.0301] | 21 |
| Elastic-net LogReg | 5 | DM | demographics | 0.0111 [-0.0073, 0.0258] | 22 |
| kNN | 1 | Typical Chest Pain | symptoms_exam | 0.0952 [0.0516, 0.1418] | 25 |
| kNN | 2 | Age | demographics | 0.0238 [-0.0038, 0.0703] | 19 |
| kNN | 3 | Region RWMA | lab_echo | 0.0128 [-0.0037, 0.0257] | 21 |
| kNN | 4 | Current Smoker | demographics | 0.0071 [-0.0076, 0.0250] | 12 |
| kNN | 5 | Tinversion | ecg | 0.0068 [-0.0078, 0.0319] | 11 |
| SVM (RBF) | 1 | Typical Chest Pain | symptoms_exam | 0.0819 [0.0203, 0.1256] | 25 |
| SVM (RBF) | 2 | Age | demographics | 0.0289 [0.0007, 0.0516] | 23 |
| SVM (RBF) | 3 | Region RWMA | lab_echo | 0.0090 [-0.0019, 0.0215] | 18 |
| SVM (RBF) | 4 | HTN | demographics | 0.0090 [0.0018, 0.0188] | 21 |
| SVM (RBF) | 5 | Tinversion | ecg | 0.0086 [-0.0045, 0.0233] | 18 |
| MLP v2 (early stopping tuned in inner CV) | 1 | Typical Chest Pain | symptoms_exam | 0.0797 [0.0246, 0.1356] | 25 |
| MLP v2 (early stopping tuned in inner CV) | 2 | Age | demographics | 0.0361 [0.0026, 0.0750] | 22 |
| MLP v2 (early stopping tuned in inner CV) | 3 | Region RWMA | lab_echo | 0.0243 [0.0056, 0.0521] | 24 |
| MLP v2 (early stopping tuned in inner CV) | 4 | DM | demographics | 0.0135 [-0.0040, 0.0318] | 17 |
| MLP v2 (early stopping tuned in inner CV) | 5 | HTN | demographics | 0.0130 [-0.0054, 0.0285] | 18 |
| GaussianNB | 1 | Region RWMA | lab_echo | 0.0882 [0.0257, 0.1544] | 25 |
| GaussianNB | 2 | Nonanginal | symptoms_exam | 0.0282 [-0.0002, 0.0981] | 18 |
| GaussianNB | 3 | Q Wave | ecg | 0.0255 [-0.0005, 0.0663] | 19 |
| GaussianNB | 4 | St Elevation | ecg | 0.0255 [-0.0006, 0.0548] | 19 |
| GaussianNB | 5 | Poor R Progression | ecg | 0.0235 [-0.0044, 0.0742] | 14 |

- **GaussianNB quality note:** weak model (AUC 0.82, 71% saturated probabilities): importances explain a poor predictor

Full 54-feature tables are in `reports/stage6g_permutation_importance.csv`.

### Importance agreement with Stage 5b SHAP

Spearman correlation between each model's permutation importance rank (1 = largest mean AUC decrease) and Stage 5b SHAP `rank_overall` from `reports/stage5b_shap_stability.csv` (1 = largest mean |SHAP|). This is a descriptive rank-agreement check, not a comparison of model performance.

| model | SHAP reference | Spearman | features | quality note |
|---|---|---|---|---|
| Elastic-net LogReg | LogReg | 0.709 | 54 |  |
| Elastic-net LogReg | RandomForest | 0.515 | 54 |  |
| kNN | LogReg | 0.376 | 54 |  |
| kNN | RandomForest | 0.244 | 54 |  |
| SVM (RBF) | LogReg | 0.474 | 54 |  |
| SVM (RBF) | RandomForest | 0.225 | 54 |  |
| MLP v2 (early stopping tuned in inner CV) | LogReg | 0.730 | 54 |  |
| MLP v2 (early stopping tuned in inner CV) | RandomForest | 0.548 | 54 |  |
| GaussianNB | LogReg | 0.257 | 54 | weak model (AUC 0.82, 71% saturated probabilities): importances explain a poor predictor |
| GaussianNB | RandomForest | 0.161 | 54 | weak model (AUC 0.82, 71% saturated probabilities): importances explain a poor predictor |

### EBM global term importances (single fit, not per-fold)

One full-data fit on all 303 Set-D rows with `ExplainableBoostingClassifier` and `interactions=0; learning_rate=0.01; outer_bags=4; max_rounds=300; random_state=42; n_jobs=1`; there are no per-fold refits. `fit_scope` is `single fit, not per-fold`. Values are exact global term importances (`avg_weight`) with one-hot terms summed back to the original features. This is a descriptive faithfulness reference, not an out-of-fold performance estimate.

| rank | feature | domain | importance |
|---|---|---|---|
| 1 | Typical Chest Pain | symptoms_exam | 0.6573 |
| 2 | Atypical | symptoms_exam | 0.4886 |
| 3 | Region RWMA | lab_echo | 0.3495 |
| 4 | Age | demographics | 0.3088 |
| 5 | DM | demographics | 0.2553 |
| 6 | EF-TTE | lab_echo | 0.2459 |
| 7 | HTN | demographics | 0.2351 |
| 8 | TG | lab_echo | 0.2342 |
| 9 | Dyspnea | symptoms_exam | 0.2288 |
| 10 | Tinversion | ecg | 0.2063 |

### Outputs

| file | contents |
|---|---|
| `reports/stage6g_oof.csv` | 18180 OOF rows (12 models x 1515) |
| `reports/stage6g_oof_<model>.csv` | per-model checkpoints; both MLP specs retained (`stage6g_oof_mlp.csv` untouched and `stage6g_oof_mlp_v2.csv`) |
| `reports/stage6g_models.csv` | 12 model metric rows with CIs |
| `reports/stage6g_fold_metrics.csv` | 300 fold metric rows |
| `reports/stage6g_paired.csv` | 11 AUC comparisons vs LogReg with Holm |
| `reports/stage6g_paired_all_pairs.csv` | 66 exploratory all-pairs AUC rows |
| `reports/stage6g_paired_brier.csv` | 11 paired Brier comparisons vs LogReg (secondary, exploratory) |
| `reports/stage6g_calibration.csv` | 12 calibration summary rows |
| `reports/stage6g_reliability.csv` | 118 reliability-bin rows |
| `reports/stage6g_permutation_importance.csv` | 270 permutation-importance rows |
| `reports/stage6g_importance_agreement.csv` | 10 Spearman agreement rows |
| `reports/stage6g_ebm_global_importance.csv` | 54 EBM global term rows (single fit, not per-fold) |
| `figures/stage6g_calibration.png` | calibration/reliability figure |
| `figures/stage6g_auc_forest.png` | ROC-AUC forest figure |
| `reports/stage6g_versions.txt` | resolved dependency versions for Stage 6g |

### Verification

- `check_data_hashes()` runs at the start of `main()`; seed is 42 throughout and `n_jobs=1`.
- OOF table: 12 x 1515 = 18180 rows, 303 unique patients, finite probabilities in [0, 1]; 25 folds per model give 300 fold rows.
- Paired tables carry 1,000 CI draws and 10,000 p-value draws in every row; raw p-values at the floor are shown as `< 0.0002 (floor 2/(n+1))`.
- Importance: 270 rows (5 models x 54 features), 10 agreement rows, and 54 EBM global term rows with `fit_scope = single fit, not per-fold`.
- `tests/test_stage6g.py` recomputes metrics, paired/Holm values, calibration, importance agreement and EBM outputs from the CSVs, and checks LeakGuard plus same-seed determinism.

### 5-line plain-English summary

1. The highest point-estimate ROC-AUC is Elastic-net LogReg (0.929 [0.898, 0.954]), but ranking by point estimate alone is not a comparison.
2. Against LogReg, 3 of 11 raw paired AUC CIs exclude zero and 2 remain clear after Holm adjustment (the clear results are listed above); no other model is declared different when the interval contains zero.
3. Across all 66 exploratory pairwise comparisons, 22 survive Holm adjustment; the top-3 point-estimate round robin has no clear pair after Holm, so point-estimate ordering is not a decisive comparison.
4. Secondary paired Brier comparisons (secondary, exploratory (pre-declared)) have 4 clear models after Holm, and the no-skill Brier reference from OOF prevalence is 0.204686.
5. mlp_v2 was added after seeing mlp v1 and both are reported; inner CV tuned on ROC-AUC so calibration was not optimised, importance is descriptive (GaussianNB's importances explain a weak predictor), and the EBM term table is a single fit, not per-fold.

### Limitations

- The cohort has 303 patients and only 1515 repeated outer-test rows; the 25 folds reuse the same patients, so fold percentiles and paired intervals describe fold-to-fold variation rather than a new external sample. External validation is still required.
- Brier, calibration slope/intercept, ECE and saturation rate were not tuned; their comparisons are secondary/exploratory. Inner CV selected hyperparameters on ROC-AUC.
- Permutation importance is computed on encoded columns and summed back to original features: correlated features can share credit, and summing one-hot decreases can mask opposite category effects. It is a predictive attribution, not a causal effect.
- The GaussianNB rows are flagged as a weak model: high AUC rank agreement with SHAP does not make its probabilities reliable (saturation is high).
- EBM global term importances come from one full-data fit (single fit, not per-fold) and are a descriptive faithfulness reference only; they are not out-of-fold performance evidence.
- mlp_v2 was added after seeing mlp v1; both specifications are reported to keep the post-hoc sensitivity check transparent, and no model is named a winner where a paired interval contains zero.
<!-- STAGE6G_END -->

<!-- STAGE6I_START -->
## Stage 6i - Null reference for SHAP rankings

**This section was added after seeing the two Stage 6c shuffle-ranking failures. It does not reclassify them.** The Stage 6c checks `shuffle_ranking_below_real_logreg = 0.547758338` and `shuffle_ranking_below_real_random_forest = 0.566979652` both recorded `passed = False` against the unchanged `< 0.5` threshold and seed 42. **Both remain failed.** No Stage 6c threshold, seed, check, source file, or output was changed by Stage 6i.

**Pre-declaration amended before results, after the Holm floor was found (min Holm p = 54/101).** The original plan used 100 null draws, empirical p-values and a Holm adjustment over 54 features. With 100 null draws the smallest attainable raw p was 1/101 and the smallest attainable Holm p was 54/101, so no feature could ever clear 0.05. Before any Stage 6i result existed, Part B was replaced by the descriptive screen below (no p-values, no Holm), H2 was strengthened to require adjusted R2 >= 0.10 **and** an overall regression F-test p < 0.05, and H1 was changed to 10 full replicates with a replicate-level verdict rule. These amendments are recorded here, not presented as pre-registration.

### Protocol

- 10 full label-shuffle replicates per model x 25 outer folds = 250 fold-shuffles per model (500 total). One shuffle seed per replicate is applied to the fit rows of every outer fold; test rows and test labels are never shuffled or fitted.
- The fit subset, per-fold best parameters, pipeline, SHAP extraction and one-hot aggregation are the Stage 6c protocol: 75% of each outer training fold, fixed fold parameters, mean absolute SHAP on the fold's test rows, and the same 25 repeated stratified outer splits.
- Stage 6c's 0.548 / 0.567 are means of 125 fold-level Spearman correlations (25 folds x 5 shuffles), not global ranking correlations. Stage 6i reports the same fold-level statistic over 250 fold-shuffles and a new replicate-level statistic: the replicate-mean ranking across all 25 folds versus the real 25-fold mean ranking.
- Feature space: 54 effective features (23 numeric continuous, 11 numeric binary, 20 one-hot categorical), 77 encoded columns after label-free one-hot encoding. `Exertional CP` remains dropped as constant.

### H1 - Is the failed check a shuffle artifact?

| Model | Level | n | Mean | SD | Min | Max | Share < 0.5 | Stage 6c / verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LogReg | fold | 250 | 0.549 | 0.086 | 0.250 | 0.749 | 28.0% | 0.548 (Stage 6c) |
| LogReg | replicate | 10 | 0.758 | 0.041 | 0.677 | 0.807 | 0.0% | failure is reproducible |
| RandomForest | fold | 250 | 0.553 | 0.072 | 0.370 | 0.715 | 23.6% | 0.567 (Stage 6c) |
| RandomForest | replicate | 10 | 0.656 | 0.026 | 0.619 | 0.707 | 0.0% | failure is reproducible |

The pre-declared H1 rule: the failure is a shuffle artifact **only if more than 50% of replicate-level Spearmans are below 0.5**; otherwise it is reproducible. The failure is reproducible in both models. The Stage 6i fold-level mean (0.549 LogReg, 0.553 RandomForest) is the statistic directly comparable to Stage 6c's 0.548 / 0.567 and closely matches it. The replicate-level mean (0.758 LogReg, 0.656 RandomForest) is a new, lower-noise statistic and is the one used for the pre-declared verdict. It remains above 0.5 in every replicate of both models.

### H2 - Label-free property baseline

The property baseline uses **no labels**. For every feature it records: kind (numeric continuous, numeric binary, or one-hot categorical); the number of encoded columns; the variance of the scaled column (1 for standardized numeric columns by construction, and the mean of p(1-p) over one-hot levels); binary prevalence (positive level documented, zero-filled for non-binary features); and the mean absolute Pearson correlation with columns of other features. The response is the feature rank; continuous predictors are rank-transformed, kind enters as two dummies with numeric continuous as the reference, and prevalence is paired with a binary indicator.

| Ranking | Model | n | k | R2 | Adjusted R2 | F | F p | H2 rule met |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| shuffled | LogReg | 54 | 7 | 0.751 | 0.713 | 19.797 | 6.12e-12 | True |
| shuffled | RandomForest | 54 | 7 | 0.868 | 0.848 | 43.252 | 3.81e-18 | True |
| real | LogReg | 54 | 7 | 0.678 | 0.629 | 13.845 | 1.73e-09 |  |
| real | RandomForest | 54 | 7 | 0.577 | 0.513 | 8.965 | 6.36e-07 |  |

Dropped predictors (constant or perfectly collinear in the design): LogReg: none; RandomForest: none.

H2 is **confirmed**: adjusted R2 = 0.713 (LogReg) and 0.848 (RandomForest), with overall F-test p = 6.12e-12 and 3.81e-18. Both models meet the pre-declared rule. The shuffled ranking is strongly associated with coarse label-free properties; the strongest univariate associations with it are LogReg prevalence_binary = 0.891 (n=29); RandomForest prevalence_binary = 0.910 (n=29). Because the real ranking shows a similar association (H3 below), the Stage 6c failure is consistent with both rankings being shaped by structural feature properties rather than by label-specific signal alone. This is an association from 54 features, not proof of cause; the Stage 6c check was not changed.

H3 is descriptive only. On the **real** ranking, adjusted R2 = 0.629 (LogReg) and 0.513 (RandomForest), with F-test p = 1.73e-09 and 6.36e-07. The same coarse properties are therefore compared with the ranking the explanation is meant to recover; no pass/fail rule is attached.

Property Spearman correlations (real and shuffled rankings):

| Model | Ranking | n encoded cols | Scaled variance | Binary prevalence | Mean abs corr other |
| --- | --- | --- | --- | --- | --- |
| LogReg | real | -0.590 | 0.705 | 0.864 | 0.585 |
| LogReg | shuffled | -0.560 | 0.691 | 0.891 | 0.569 |
| RandomForest | real | -0.439 | 0.555 | 0.824 | 0.601 |
| RandomForest | shuffled | -0.504 | 0.616 | 0.910 | 0.454 |

### Part B - Null-importance screen (added after seeing the shuffle failures)

**Screening, not a significance test; conservative because a 25-fold mean is compared with single-fold null values.** For each model and feature, the table reports the real mean absolute SHAP (mean over 25 folds), the null mean, the null 95th percentile over the single-fold null values, n_null, and `clears_null = real_mean > null_p95`. It also reports how many of the 25 real fold-level importances exceed the null 95th percentile. There are no p-values and no Holm adjustment.

| Model | Features | Clear null | Stage 5b top-10 | Top-10 not clearing | Top-10 features not clearing | Clear but not Stage 5b top-10 |
| --- | --- | --- | --- | --- | --- | --- |
| LogReg | 54 | 3 | 10 | 7 | DM, Tinversion, HTN, TG, FH, EF-TTE, Dyspnea | none |
| RandomForest | 54 | 9 | 10 | 3 | FBS, TG, BP | Tinversion, DM |

Top five features by real importance in each model (full table in `reports/stage6i_null_importance.csv`):

| Model | Feature | Real mean | Null mean | Null p95 | Clears null | Stage 5b rank |
| --- | --- | --- | --- | --- | --- | --- |
| LogReg | Typical Chest Pain | 0.5950 | 0.0953 | 0.3883 | True | 1 |
| LogReg | Age | 0.3154 | 0.0615 | 0.2249 | True | 2 |
| LogReg | Region RWMA | 0.3001 | 0.0623 | 0.2261 | True | 3 |
| LogReg | DM | 0.2573 | 0.0834 | 0.3316 | False | 5 |
| LogReg | Tinversion | 0.2470 | 0.0769 | 0.3145 | False | 6 |
| RandomForest | Typical Chest Pain | 0.0669 | 0.0033 | 0.0094 | True | 1 |
| RandomForest | Atypical | 0.0638 | 0.0052 | 0.0154 | True | 2 |
| RandomForest | Age | 0.0332 | 0.0100 | 0.0207 | True | 3 |
| RandomForest | EF-TTE | 0.0270 | 0.0067 | 0.0145 | True | 4 |
| RandomForest | Region RWMA | 0.0205 | 0.0043 | 0.0088 | True | 5 |

The screen clears 3/54 LogReg features and 9/54 RandomForest features. Stage 5b top-10 features that do **not** clear the null 95th percentile: LogReg = DM, Tinversion, HTN, TG, FH, EF-TTE, Dyspnea; RandomForest = FBS, TG, BP. Survivor comparison with the Stage 5b top-10 lists: LogReg survivors in Stage 5b top-10 = Typical Chest Pain, Age, Region RWMA; survivors not in Stage 5b top-10 = none; RandomForest survivors in Stage 5b top-10 = Typical Chest Pain, Atypical, Age, EF-TTE, Region RWMA, HTN, Nonanginal; survivors not in Stage 5b top-10 = Tinversion, DM. Because a 25-fold mean is compared with single-fold null values, this screen is conservative and is not evidence that the remaining features are unimportant.

### Five-line summary

1. The Stage 6c shuffle-ranking checks failed (0.547758 LogReg, 0.566980 RandomForest) and remain failed; the `< 0.5` threshold, seed 42, check code and Stage 6c outputs are unchanged.
2. H1: over 10 replicates per model, fold-level mean Spearman was 0.549 (LogReg) and 0.553 (RandomForest); replicate-level share below 0.5 was 0.0% and 0.0%, so the failure is reproducible in both models.
3. H2 is confirmed: adjusted R2 = 0.713 (LogReg) and 0.848 (RandomForest), with overall F-test p = 6.12e-12 and 3.81e-18; the shuffled ranking is strongly associated with coarse label-free properties, and the real ranking shows a similar association.
4. Part B is a descriptive screen, not a significance test: 3/54 LogReg and 9/54 RandomForest features clear the null 95th percentile; 7 LogReg and 3 RandomForest Stage 5b top-10 features do not clear it.
5. Stage 6i is post-hoc and additive; no Stage 6c file, threshold, seed or check was changed, and no Stage 6i result is a significance test.

### Limitations

- Post-hoc: this analysis was added after the Stage 6c failures were seen, so it cannot reclassify those checks.
- Replicate-level Spearman is a global ranking correlation over 25 folds; fold-level values are not independent.
- Part B compares a 25-fold mean with single-fold null values, which is deliberately conservative. It has no p-values and no multiplicity adjustment.
- The property baseline is coarse and label-free; an association is not a causal explanation.
- Stage 5b top-10 membership is used only for comparison. Real Stage 6i rankings come from the Stage 6c SHAP cache, whose mean absolute SHAP differs slightly from Stage 5b.
- No new data were collected; this is a re-analysis of the same 303 ZAS rows.

### Outputs

- `reports/stage6i_shuffle_distribution.csv` - H1 fold-level and replicate-level distributions.
- `reports/stage6i_property_baseline.csv` - label-free properties and real/shuffled ranks.
- `reports/stage6i_property_associations.csv` - property Spearman correlations.
- `reports/stage6i_rank_regression.csv` and `stage6i_rank_coefficients.csv` - H2/H3 rank regressions.
- `reports/stage6i_null_importance.csv` - Part B screen, including the Stage 5b top-10 comparison.
- `reports/stage6i_shuffle_folds.csv`, `stage6i_null_folds.csv` and `stage6i_replicate_spearman.csv` - raw audit tables.
- `figures/stage6i_null_importance.png` - real importance versus the null 95th percentile band.

Run the full analysis with `.venv/Scripts/python.exe -m src.stage6i`, regenerate this section with `--write-readme`, and run `--smoke` first for timings. Tests recompute the tables from the saved CSVs.
<!-- STAGE6I_END -->

<!-- STAGE6H_START -->
## Stage 6h - Cross-fit post-hoc calibration of all 12 models

Run: `.venv/Scripts/python.exe -m src.stage6h` (helpers: `--predeclare`, `--smoke`, `--write-readme`; `--strict-check` is reserved and not implemented or run).

### Pre-declared questions (written before results were generated)

- Q1 (primary): after cross-fitted calibration, does elastic-net's Brier advantage over LogReg (raw: -0.0154) persist? Evaluate separately for Platt and isotonic, vs LogReg calibrated the same way.
- Q2 (secondary): does the Brier spread (max-min and SD) across the ten models that tie on AUC (logreg, random_forest, xgboost, svm, lightgbm, stack, knn, mlp_v2, elasticnet, ebm) shrink after calibration? gnb and mlp v1 are excluded from this family; say so and why (they are clearly worse on AUC).
- Q3 (descriptive): which models are NOT rescued? Pre-declared rule: "not rescued" = after calibration ECE > 0.05 OR saturation share (share of p<0.01 or p>0.99) > 0.20. These thresholds are fixed now and are not to be changed after seeing results.

All Brier comparisons, Q2 and Q3 are **secondary, exploratory**; Q3 is descriptive.

### Protocol

- Input: `reports/stage6g_oof.csv` with 18,180 rows (12 models x 1515 rows = 303 patients x 5 repeats; 1080 event rows). The pooled OOF prevalence is 0.712871, so the no-skill Brier reference prevalence x (1 - prevalence) is 0.204686.
- For each repeat `r` in 0..4, the 303 patients are split into 5 calibration folds with `StratifiedKFold(5, shuffle=True, random_state=42+r)` on `y_true`; the same patient-to-fold assignment (`cal_fold`) is used for every model and calibrator. For each calibration fold `k` and model, the calibrator is fit on the OOF predictions of the other folds' patients in that repeat and applied to fold `k`. Every patient is calibrated exactly once per repeat per calibrator and never by a calibrator that saw that patient's row.
- Calibrators, reported separately: `none` (raw, kept for reference); Platt (`LogisticRegression(C=1e6, solver="lbfgs")` on `logit(clip(p, 1e-6, 1-1e-6))`); Isotonic (`IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)`). `stage6h_oof_calibrated.csv` contains 54,540 rows (12 models x 3 calibrators x 1515 rows).
- **Caveat:** The OOF predictions used to fit each calibrator come from models whose training folds may have contained the evaluated patient, so this is cross-fitted post-hoc recalibration, not fully nested calibration; strict nesting would need refits (EBM alone took 75 min).
- `--strict-check` is OFF by default and was not run. The flag is reserved only: if passed it prints `not implemented: Stage 6h is cross-fitted post-hoc calibration, not fully nested` and exits non-zero; no nested refits were implemented.

### Calibration metrics by model and calibrator

Pooled OOF calibration metrics; bootstrap 95% CIs use 1,000 patient-cluster draws (seed 42). Brier, calibration slope/intercept, ECE (10 equal-width bins), saturation share (p<0.01 or p>0.99), pooled ROC-AUC before and after, and distinct calibrated probability counts are all reported in `reports/stage6h_calibration.csv`; the table shows Brier [95% CI] and point values for the other metrics.

| Calibrator | Model | Brier [95% CI] | Slope | Intercept | ECE | Saturation | ROC-AUC raw -> cal | Distinct p raw -> cal |
|---|---|---|---|---|---|---|---|---|
| None (raw) | LogReg | 0.1134 [0.0969, 0.1312] | 1.864 | -0.542 | 0.101 | 0.053 | 0.918 -> 0.918 | 1513 -> 1513 |
| None (raw) | RandomForest | 0.1154 [0.0994, 0.1330] | 2.000 | -0.507 | 0.107 | 0.000 | 0.914 -> 0.914 | 935 -> 935 |
| None (raw) | XGBoost | 0.1077 [0.0828, 0.1324] | 0.673 | 0.037 | 0.043 | 0.291 | 0.899 -> 0.899 | 1503 -> 1503 |
| None (raw) | SVM (RBF) | 0.1003 [0.0784, 0.1229] | 0.958 | 0.207 | 0.038 | 0.057 | 0.921 -> 0.921 | 1513 -> 1513 |
| None (raw) | LightGBM | 0.1147 [0.0870, 0.1438] | 0.398 | 0.064 | 0.088 | 0.581 | 0.901 -> 0.901 | 1514 -> 1514 |
| None (raw) | Four-domain stack | 0.1156 [0.0983, 0.1342] | 1.707 | -0.404 | 0.076 | 0.000 | 0.906 -> 0.906 | 1515 -> 1515 |
| None (raw) | kNN | 0.1283 [0.1121, 0.1438] | 1.972 | 0.014 | 0.114 | 0.018 | 0.895 -> 0.895 | 1265 -> 1265 |
| None (raw) | GaussianNB | 0.2531 [0.2116, 0.2940] | 0.141 | 1.206 | 0.255 | 0.708 | 0.821 -> 0.821 | 989 -> 989 |
| None (raw) | MLP spec v1 (early_stopping=True fixed) | 0.1943 [0.1798, 0.2101] | 1.022 | 0.336 | 0.070 | 0.000 | 0.668 -> 0.668 | 1515 -> 1515 |
| None (raw) | MLP v2 (early stopping tuned in inner CV) | 0.1241 [0.0967, 0.1549] | 0.364 | 0.181 | 0.103 | 0.626 | 0.913 -> 0.913 | 1459 -> 1459 |
| None (raw) | Elastic-net LogReg | 0.0980 [0.0811, 0.1167] | 1.509 | -0.219 | 0.062 | 0.050 | 0.929 -> 0.929 | 1515 -> 1515 |
| None (raw) | EBM | 0.1026 [0.0804, 0.1261] | 0.863 | -0.043 | 0.031 | 0.208 | 0.912 -> 0.912 | 1515 -> 1515 |
| Platt | LogReg | 0.1021 [0.0816, 0.1238] | 0.943 | 0.034 | 0.039 | 0.192 | 0.918 -> 0.916 | 1513 -> 1515 |
| Platt | RandomForest | 0.1037 [0.0820, 0.1273] | 0.964 | 0.015 | 0.029 | 0.126 | 0.914 -> 0.910 | 935 -> 1392 |
| Platt | XGBoost | 0.1086 [0.0865, 0.1307] | 0.961 | 0.019 | 0.032 | 0.080 | 0.899 -> 0.895 | 1503 -> 1515 |
| Platt | SVM (RBF) | 0.1021 [0.0799, 0.1245] | 0.967 | 0.022 | 0.035 | 0.067 | 0.921 -> 0.918 | 1513 -> 1515 |
| Platt | LightGBM | 0.1082 [0.0862, 0.1307] | 0.955 | 0.029 | 0.031 | 0.093 | 0.901 -> 0.896 | 1514 -> 1473 |
| Platt | Four-domain stack | 0.1095 [0.0896, 0.1313] | 0.963 | 0.025 | 0.019 | 0.059 | 0.906 -> 0.902 | 1515 -> 1515 |
| Platt | kNN | 0.1175 [0.0944, 0.1402] | 0.972 | 0.018 | 0.024 | 0.092 | 0.895 -> 0.892 | 1265 -> 1384 |
| Platt | GaussianNB | 0.1468 [0.1265, 0.1690] | 0.939 | 0.048 | 0.044 | 0.000 | 0.821 -> 0.820 | 989 -> 899 |
| Platt | MLP spec v1 (early_stopping=True fixed) | 0.1912 [0.1704, 0.2131] | 0.908 | 0.088 | 0.030 | 0.000 | 0.668 -> 0.662 | 1515 -> 1515 |
| Platt | MLP v2 (early stopping tuned in inner CV) | 0.1073 [0.0872, 0.1289] | 0.978 | 0.010 | 0.023 | 0.157 | 0.913 -> 0.911 | 1459 -> 1382 |
| Platt | Elastic-net LogReg | 0.0946 [0.0738, 0.1167] | 0.968 | 0.012 | 0.021 | 0.202 | 0.929 -> 0.926 | 1515 -> 1515 |
| Platt | EBM | 0.1052 [0.0839, 0.1273] | 0.946 | 0.031 | 0.029 | 0.138 | 0.912 -> 0.907 | 1515 -> 1514 |
| Isotonic | LogReg | 0.1026 [0.0812, 0.1251] | 0.554 | 0.183 | 0.034 | 0.272 | 0.918 -> 0.907 | 1513 -> 161 |
| Isotonic | RandomForest | 0.1096 [0.0857, 0.1359] | 0.585 | 0.205 | 0.044 | 0.202 | 0.914 -> 0.899 | 935 -> 180 |
| Isotonic | XGBoost | 0.1118 [0.0883, 0.1355] | 0.590 | 0.256 | 0.030 | 0.195 | 0.899 -> 0.888 | 1503 -> 179 |
| Isotonic | SVM (RBF) | 0.1052 [0.0831, 0.1289] | 0.595 | 0.163 | 0.027 | 0.230 | 0.921 -> 0.907 | 1513 -> 181 |
| Isotonic | LightGBM | 0.1105 [0.0874, 0.1343] | 0.578 | 0.249 | 0.031 | 0.224 | 0.901 -> 0.889 | 1514 -> 190 |
| Isotonic | Four-domain stack | 0.1129 [0.0926, 0.1360] | 0.479 | 0.277 | 0.032 | 0.281 | 0.906 -> 0.896 | 1515 -> 176 |
| Isotonic | kNN | 0.1213 [0.0973, 0.1449] | 0.606 | 0.149 | 0.031 | 0.263 | 0.895 -> 0.882 | 1265 -> 184 |
| Isotonic | GaussianNB | 0.1435 [0.1211, 0.1680] | 0.807 | 0.130 | 0.041 | 0.012 | 0.821 -> 0.817 | 989 -> 161 |
| Isotonic | MLP spec v1 (early_stopping=True fixed) | 0.1945 [0.1735, 0.2174] | 0.219 | 0.674 | 0.043 | 0.039 | 0.668 -> 0.646 | 1515 -> 178 |
| Isotonic | MLP v2 (early stopping tuned in inner CV) | 0.1108 [0.0904, 0.1321] | 0.575 | 0.180 | 0.034 | 0.254 | 0.913 -> 0.900 | 1459 -> 190 |
| Isotonic | Elastic-net LogReg | 0.0992 [0.0771, 0.1225] | 0.565 | 0.150 | 0.036 | 0.308 | 0.929 -> 0.916 | 1515 -> 164 |
| Isotonic | EBM | 0.1085 [0.0852, 0.1328] | 0.613 | 0.174 | 0.035 | 0.271 | 0.912 -> 0.898 | 1515 -> 182 |

Raw bootstrap p-values below use shared patient-bootstrap draws (10,000 draws); the two-sided resolution floor is 2/(10000+1) = 0.0002, displayed as `< 0.0002 (floor 2/(n+1))`. Holm adjustment is over 11 comparisons within each calibrator; the Holm resolution floor is 11 x 2/(10000+1) = 0.0022.

### Q1 (primary) - Elastic-net Brier advantage vs LogReg

All Brier differences are **secondary, exploratory** and are model minus LogReg calibrated the same way (negative favors the model).

| Calibrator | Brier diff vs LogReg [95% CI] | Raw bootstrap p | Holm p | Holm verdict |
|---|---|---|---|---|
| None (raw) | -0.0154 [-0.0215, -0.0093] | < 0.0002 (floor 2/(n+1)) | 0.0022 | lower Brier than LogReg |
| Platt | -0.0075 [-0.0143, -0.0003] | 0.0464 | 0.3712 | no clear difference |
| Isotonic | -0.0034 [-0.0111, 0.0045] | 0.4248 | 1.0000 | no clear difference |

Q1 answer: after calibration, the Brier advantage does not persist as a clear difference after Holm adjustment under either Platt or isotonic calibration. None (raw) reference: before calibration the advantage is clear (difference -0.0154, 95% CI -0.0215 to -0.0093, clear after Holm); Platt: the point estimate still favors elastic-net (difference -0.0075) but it is not clear after Holm; Isotonic: the point estimate still favors elastic-net (difference -0.0034) but the 95% CI includes 0, so the advantage is not clear.

### Q2 (secondary, exploratory) - Brier spread across the ten AUC-tied models

The pre-declared ten-model family is `logreg, random_forest, xgboost, svm, lightgbm, stack, knn, mlp_v2, elasticnet, ebm`. gnb and mlp v1 are excluded from this family because they are clearly worse on AUC.

| Calibrator | n models | Min Brier | Max Brier | Max-min | SD | Excluded |
|---|---|---|---|---|---|---|
| None (raw) | 10 | 0.0980 | 0.1283 | 0.0303 | 0.0099 | gnb,mlp |
| Platt | 10 | 0.0946 | 0.1175 | 0.0228 | 0.0060 | gnb,mlp |
| Isotonic | 10 | 0.0992 | 0.1213 | 0.0222 | 0.0061 | gnb,mlp |

Q2 answer: relative to raw, the max-min Brier spread shrinks under both Platt and isotonic calibration, and the SD shrinks under both. Platt: max-min 0.0303 -> 0.0228 (shrinks); SD 0.0099 -> 0.0060 (shrinks); Isotonic: max-min 0.0303 -> 0.0222 (shrinks); SD 0.0099 -> 0.0061 (shrinks). Excluded models: gnb, mlp (clearly worse on AUC). Q2 is secondary, exploratory.

### Q3 (descriptive; secondary, exploratory) - Which models are NOT rescued?

Pre-declared rule: not rescued = ECE > 0.05 OR saturation share (p<0.01 or p>0.99) > 0.20. This rule and its thresholds are fixed and were not changed after seeing results; Q3 is secondary, exploratory.

Q3 answer: Platt: 1 model(s) not rescued - Elastic-net LogReg (saturation > 0.20); Isotonic: 9 model(s) not rescued - LogReg (saturation > 0.20); RandomForest (saturation > 0.20); SVM (RBF) (saturation > 0.20); LightGBM (saturation > 0.20); Four-domain stack (saturation > 0.20); kNN (saturation > 0.20); MLP v2 (early stopping tuned in inner CV) (saturation > 0.20); Elastic-net LogReg (saturation > 0.20); EBM (saturation > 0.20).

| Calibrator | Model | ECE | Saturation | Not rescued | Reason |
|---|---|---|---|---|---|
| Platt | Elastic-net LogReg | 0.021 | 0.202 | True | saturation > 0.20 |
| Isotonic | LogReg | 0.034 | 0.272 | True | saturation > 0.20 |
| Isotonic | RandomForest | 0.044 | 0.202 | True | saturation > 0.20 |
| Isotonic | SVM (RBF) | 0.027 | 0.230 | True | saturation > 0.20 |
| Isotonic | LightGBM | 0.031 | 0.224 | True | saturation > 0.20 |
| Isotonic | Four-domain stack | 0.032 | 0.281 | True | saturation > 0.20 |
| Isotonic | kNN | 0.031 | 0.263 | True | saturation > 0.20 |
| Isotonic | MLP v2 (early stopping tuned in inner CV) | 0.034 | 0.254 | True | saturation > 0.20 |
| Isotonic | Elastic-net LogReg | 0.036 | 0.308 | True | saturation > 0.20 |
| Isotonic | EBM | 0.035 | 0.271 | True | saturation > 0.20 |

Full model x calibrator flags (including raw reference) are in `reports/stage6h_not_rescued.csv`.

### Limitations

- **Cross-fitted post-hoc recalibration, not fully nested calibration:** The OOF predictions used to fit each calibrator come from models whose training folds may have contained the evaluated patient, so this is cross-fitted post-hoc recalibration, not fully nested calibration; strict nesting would need refits (EBM alone took 75 min).
- The OOF rows reuse the same 303 patients across 5 repeats and 25 outer folds; patient-cluster bootstraps account for within-patient correlation but do not create a new external sample. External validation is still required.
- Platt and isotonic calibrators use fixed settings (Platt `C=1e6`; default isotonic); they were not tuned, and calibration quality was not an inner-CV selection criterion. All Brier comparisons, Q2 and Q3 are secondary, exploratory.
- gnb and mlp v1 are excluded from the Q2 spread family by the pre-declared rule because they are clearly worse on AUC; their calibration results are still reported in the full tables.
- `--strict-check` is reserved only; strict nested refits were not implemented and not run.
- No new data were collected; this is a re-analysis of the same 303 ZAS patients.

### Outputs

- `reports/stage6h_oof_calibrated.csv` - cross-fitted calibrated OOF rows (`model, calibrator, row_id, repeat, fold, cal_fold, y_true, p_raw, p_cal`).
- `reports/stage6h_calibration.csv` - per model x calibrator calibration metrics and patient-bootstrap 95% CIs.
- `reports/stage6h_paired_brier.csv` - paired Brier differences vs LogReg by calibrator, Holm-adjusted; Q1 rows flagged.
- `reports/stage6h_spread.csv` - Q2 Brier spread across the ten-model family.
- `reports/stage6h_not_rescued.csv` - Q3 pre-declared rule flags per model x calibrator.
- `figures/stage6h_before_after.png` - Brier dumbbell before and after Platt/isotonic calibration with the no-skill line.
- `figures/stage6h_reliability_after.png` - Platt-calibrated reliability panels with thin predicted-probability histograms.

Tests recompute the tables from `stage6h_oof_calibrated.csv`; figures use one blue accent for LogReg and no red.
<!-- STAGE6H_END -->

## Reproducibility

- **Fixed random seed: 42.** Stage 1 contains no stochastic step. Stages 2-6g use
  seed 42 for the outer/inner CV (`RepeatedStratifiedKFold`, 5 folds x 5 repeats
  from Stage 2, reused by Stage 6), every model and refit, the patient bootstrap
  draws (1,000 where reported), tier/conformal calibration, the SHAP fold loop,
  local recalibration repeats, permutation/SHAP negative controls and the final
  model's inner-CV selection. Stage 6 hashes and fold tables are deterministic
  across two runs (see the per-stage test files).
- **Exact versions:** `reports/versions.txt` records Python, platform, the resolved
  version of every Stage 1 package, and SHA-256 checksums of the raw and processed
  CSVs. Stage 6g records its added packages in `reports/stage6g_versions.txt`.
  `src.stage6_common.check_data_hashes()` rechecks the four data files against
  `reports/versions.txt`. `requirements.lock` pins the full working environment
  for `uv`/Docker reproduction; code + these files are enough to detect drift.
- **Raw data is immutable.** `src/data.py` refuses to overwrite `data/raw/*.csv`
  unless `--force` is passed. All cleaning is done in `src/audit.py` and written to
  `data/processed/`. Neither `data/raw` nor `data/processed` was edited in
  Stage 6; all four SHA-256 values still match `reports/versions.txt`.
- **Official sources only.** Both datasets come from UCI static endpoints:
  - 411: `https://archive.ics.uci.edu/static/public/411/extention+of+z+alizadeh+sani+dataset.zip`
  - 45: `https://archive.ics.uci.edu/static/public/45/heart+disease.zip`
- **UCI 411 importer caveat (verified 2026-12-12):** `fetch_ucirepo(id=411)` fails
  with "exists in the repository, but is not available for import"; its metadata
  has 59 blank variable names and `data_url = null`. `src/data.py` probes the
  importer, prints the failure, and uses the official static zip (the published
  59-column sheet). The raw file is therefore the complete extension table.
- **Stage 6 reruns:** `.venv/Scripts/python.exe -m src.explain` (6a),
  `python -m src.stage6b`, `python -m src.stage6c` (`--reuse` to reuse saved
  fold tables), `python -m src.stage6d`, `python -m src.stage6e`,
  `python -m src.stage6f`, `python -m src.recommend`, `python -m src.final_model`,
  `python site/build_data.py`. The full pytest suite is
  `.venv/Scripts/python.exe -m pytest tests -q`; check `reports/stage6c_checks.csv`
  (2 of 10 checks genuinely fail) and `reports/stage6f_lint.csv` (11 configured
  prompts pass; the deliberate aspirin negative control fails) when interpreting
  "all tests pass".
- **Demo and API:** `site/demo.html` opens from disk with the generated
  `site/model_params.js`/`site/demo_patients.js`; the API runs with
  `uvicorn api.main:app --host 0.0.0.0 --port 8000` or `Dockerfile`
  (`python:3.11-slim`). Docker's `build` command was documented but could not
  be verified in this environment because the Docker daemon was not running.
- **Pin workflow:** `uv pip freeze > requirements.lock` (or `uv pip install
  --python .venv/Scripts/python.exe --requirement requirements.lock` to
  recreate the environment).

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



