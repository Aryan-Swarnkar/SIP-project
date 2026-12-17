# Model card - CARP final demo model

**Model:** L2-regularised logistic regression (`LogReg`) with an isotonic
calibration map, exported as pure arithmetic for the demo API and browser page.
**Version:** Stage 6f demo, 2026-12-17 (project seed 42).
**Owner:** CARP student research project, AI&DS, MITS Gwalior.
**Status:** research prototype only.

This card is an internal transparency document. It is not a regulatory
submission and does not establish clinical readiness.

## 1. Intended use

- **Intended use:** demonstration and audit of a multi-domain diagnostic risk
  score for coronary artery disease (CAD, defined as >=50% angiographic
  narrowing) in adults with the same tabular feature set as the Z-Alizadeh Sani
  (ZAS) extension cohort. Suitable for teaching, offline evaluation and
  reviewing how a leakage-controlled pipeline behaves.
- **Users:** researchers, students, data scientists and clinician reviewers
  examining the model as a research artifact.
- **Out-of-scope uses:** clinical diagnosis, triage, treatment or discharge
  decisions, patient communication, insurance or employment decisions, and use
  on patients outside the development distribution without local validation.
- **Mandatory wording:** this is a research prototype, not clinical advice.
  Risk tiers and prompts are descriptive model outputs, not diagnoses or
  treatment orders. Feature contributions describe what drives this model's
  output; they are not evidence that a feature causes disease.

## 2. Development data

| item | value |
|---|---|
| Development cohort | ZAS extension (UCI 411), 303 patients |
| Outcome | CAD = >=50% narrowing on angiography; 216 CAD / 87 normal |
| Prevalence | 0.7129 (ZAS) |
| Inputs | 54 effective features across four domains: demographics (including risk factors and symptoms), symptoms/exam, ECG and lab/echo; 55 mapped incl. the constant `Exertional CP`, which is dropped in-pipeline |
| Feature types | 34 numeric and 20 categorical raw inputs; 77 encoded coefficient entries |
| Sex coding | Source typo `Fmale` mapped to `Female` inside the exported transformer (`value_fixes`) |
| Missing data | ZAS has no missing values; the pipeline still fits median/mode imputers inside training folds for portability |
| External data | Heart Disease (UCI 45), 920 patients across four sites, used only for external validation, never for fitting the final model |

The Heart Disease cohort has a different prevalence (pooled 0.5533; Cleveland
0.4587, Hungarian 0.3605, Switzerland 0.9350 with only 8 normal patients, VA
0.7450) and only five core shared features (age, sex, systolic BP, high-FBS,
typical chest pain), plus a rough ST-T proxy. It is a cross-cohort stress test,
not a like-for-like external validation.

## 3. Model construction

- **Final fit:** `src/final_model.py` fits the pipeline on all 303 ZAS rows.
  The regularisation strength `C=0.1` was selected by an inner 3-fold
  stratified CV search on ROC-AUC (`GridSearchCV`), seed 42. This final fit is
  for the demo service only; reported cross-validated metrics come from the
  nested CV in `reports/stage2_results.csv` and `reports/stage6d_models.csv`.
- **Pipeline:** drop known constant column -> fix `Fmale` -> numeric median
  imputation and standard scaling -> categorical most-frequent imputation and
  one-hot encoding (`handle_unknown="ignore"`) -> logistic regression.
- **Calibration:** isotonic regression fitted on the Stage 5a cross-fitted OOF
  raw probabilities (mean across 5 repeats). The isotonic knots are exported in
  `site/model_params.json`. OOF calibrated AUC is 0.9330 (a descriptive fit to
  the same OOF probabilities, not an independent test estimate).
- **Tiers:** Low/Moderate/High cutoffs selected on the final model's calibrated
  OOF risks: Low < 0.065789, High >= 0.660985. Counts: Low n=5, Moderate n=98,
  High n=200. These differ from `configs/tiers.yaml` (Stage 5a fold-local
  model) and are stored in `configs/tiers_api.yaml`.
- **Conformal sets:** split conformal at alpha=0.10 on the same OOF raw
  probabilities; `q_hat=0.5692918`. A patient is `uncertain` when the 90% set
  contains both classes or is empty.
- **Risk interval:** 95% percentile interval over 200 bootstrap coefficient
  vectors with preprocessing held fixed (preprocessing uncertainty is not
  included), passed through the final isotonic map.
- **Export:** `site/model_params.json`, `site/model_params.js`,
  `site/demo_patients.js`, `configs/tiers_api.yaml`,
  `models/final_logreg.joblib`, `reports/final_model_patients.json`,
  `reports/final_model_checks.csv`, `reports/final_model_parity.csv`.

## 4. Performance

### Internal nested CV - pooled OOF, LogReg, Set D (95% patient bootstrap CI,
1,000 draws; 1,515 rows / 303 patients)

| metric | value |
|---|---|
| ROC-AUC | 0.918 [0.885, 0.947] |
| PR-AUC | 0.963 [0.941, 0.979] |
| Accuracy | 0.836 [0.801, 0.874] |
| Precision | 0.842 [0.798, 0.882] |
| Recall (sensitivity) | 0.949 [0.924, 0.972] |
| Specificity | 0.556 [0.469, 0.639] |
| F1 | 0.892 [0.865, 0.920] |
| Brier | 0.113 [0.097, 0.131] |

### Cross-hospital validation - shared core5+STT LogReg trained on ZAS

- Pooled HD ROC-AUC 0.673 (95% CI 0.636-0.711 in the Stage 4 site-stratified
  bootstrap; 0.637-0.708 in the Stage 6b patient bootstrap).
- Site AUCs: Cleveland 0.647 [0.586, 0.710], Hungarian 0.636 [0.571, 0.702],
  Switzerland 0.541 [0.261, 0.819] (**unreliable: only 8 normal patients**),
  VA 0.585 [0.496, 0.676].
- Within-site HD CV ceiling is 0.609-0.718 at the three reliable sites, so
  most of the drop is cohort shift; removing typical chest pain (`core4`)
  changed LogReg AUC by at most 0.023 (RandomForest up to 0.047), with every
  paired interval including zero.

### Calibration diagnostics (repeat 0, 1,515 OOF rows; 500 patient-bootstrap draws)

- Fold-local isotonic (Stage 5a): slope 0.213 [0.173, 0.280], Brier 0.108,
  ECE (equal-width) 0.052; **57.8% of risks are exactly 0 or 1**, so the map is
  saturated and the slope is poor. This is reported, not hidden.
- Cross-fitted isotonic: slope 0.801 [0.588, 1.082], Brier 0.100, ECE 0.033,
  11.9% at the boundary; RF 0.808, XGBoost 0.823.
- Raw LogReg slope 1.864 [1.488, 2.447], Brier 0.113, ECE 0.101.

### Final demo model tiers and subgroups

- Final model OOF tiers: Low n=5 (0.0% CAD), Moderate n=98 (26.5%), High
  n=200 (95.0%). **Low tier is below the 30-patient reliability floor and is
  descriptive only.**
- Honest rotating tiers (Stage 6e, cutoffs selected in-fold): Low n=44,
  observed CAD 0.159 [0.079, 0.294], honest Low NPV 0.841 [0.706, 0.921];
  Moderate n=34, 0.235 [0.124, 0.400]; High n=225, 0.893 [0.846, 0.927].
- Subgroups (Stage 6e, reliability rule n<30 or <30 in either class):
  Female n=127 AUC 0.963 [0.928, 0.989]; Male n=176 AUC 0.900 [0.846, 0.951];
  age 50-60 n=116 AUC 0.957 [0.919, 0.988]; age <50 n=58 AUC 0.911 [0.830,
  0.975] reliable=no (29 normals); age >60 n=129 AUC 0.837 [0.728, 0.926]
  reliable=no (18 normals).

## 5. Explanation and decision-support outputs

- `reports/patient_explanations.csv` and
  `reports/patient_explanation_factors.csv` explain all 303 ZAS patients with
  SHAP values on the log-odds scale. Factor sentences describe model inputs,
  not biology or causation. SHAP values can share credit among correlated
  features and explain the fitted model, not the disease.
- `src/recommend.py` emits rule-based review prompts from tier, top domain and
  conformal uncertainty. The 11 configured prompts contain no drug, dose or
  procedure terms; the deliberate aspirin negative control is caught by lint.
  Clinical outcome impact of the prompts has **not** been tested, and no
  clinician survey was conducted.

## 6. Limitations and risks

- Single-site development cohort (n=303) with high prevalence and no
  prospective or temporal validation; 54 predictors for 216 unique events
  (about 4 events per variable) makes overfitting a real risk even with L2
  regularisation and nested CV.
- The final all-data model cannot be validated on held-out ZAS patients; its
  OOF calibrated AUC and tier cutoffs are in-sample summaries of cross-fitted
  predictions.
- Cross-hospital AUC is about 0.67 with a shared five-feature stress test only;
  Switzerland's 8 normal patients make its site metrics unreliable, and
  feature definitions (`typical_cp`, `stt`, BP, glucose) are not clinically
  equivalent across cohorts.
- Fold-local isotonic calibration is saturated (57.8% exact 0/1) and has a
  poor slope; cross-fitted isotonic improves this but has boundary mass of
  11.9% and intervals on small groups remain wide.
- Age <50 and >60 subgroups are flagged unreliable; age >60 has low
  specificity (0.278). No intersectional fairness analysis was performed.
- Decision threshold 0.5 is not clinically validated; a 5:1 false-negative to
  false-positive cost assumption yields a threshold of 0.066 but that cost
  ratio is hypothetical.
- The recommendation rules and explanation sentences have not been reviewed
  by clinicians or patients. The API is an unauthenticated local research
  service with no monitoring, access control or audit logging.

## 7. Ethical, legal and privacy notes

- Only public, de-identified UCI datasets (411 and 45) are used. The repository
  contains no protected health information, and `data/raw` is immutable.
- A real deployment would require governance approval, explicit permitted use,
  privacy/security review (for example HIPAA/GDPR-equivalent controls),
  authentication, audit logging, clinician oversight, prospective performance
  monitoring for drift and fairness, and a validated local recalibration and
  threshold policy.
- Do not use the demo site, API or prompts for diagnosis or treatment.

## 8. Maintenance and reproducibility

- Seed 42 throughout; Stage 2 outer splits reused by every Stage 6 analysis.
- Environment: Python 3.11, pinned `requirements.lock` (56 lines), resolved
  versions logged in `reports/versions.txt`, SHA-256 checks for raw and
  processed CSVs.
- Reproduce the demo with `python -m src.final_model` then
  `python -m src.recommend`; the browser page uses the generated
  `site/model_params.js` and `site/demo_patients.js`.
- Any retraining or change in data source, feature definitions, thresholds or
  calibration must trigger a new external validation and a new model card.
  Known gaps: no registration/protocol, no funding statement beyond student
  project status, no patient/public involvement, no clinician survey and no
  prospective impact study.
