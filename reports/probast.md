# PROBAST self-assessment

Reference: Wolff et al., **PROBAST** (Prediction model Risk Of Bias ASsessment
Tool), Ann Intern Med 2019;170:51-58 and BMJ 2019;364:l689. PROBAST judges
**risk of bias** (how likely the results are distorted) and **applicability**
(how well the study matches the intended use) across four domains:
participants, predictors, outcome and analysis. Judgements below use the
standard Low / Unclear / High categories and are the project's own
self-assessment.

**Target question assessed:** diagnosis of CAD (>=50% angiographic narrowing)
using the 303-patient ZAS development cohort and the 920-patient Heart Disease
external cohort. The final all-data model has no independent hold-out cohort
of its own; the Stage 4/6b shared-feature models are cross-hospital
validations of a different (five/six-feature) model.

## Summary table

| Domain | Risk of bias (development) | Applicability concern | Overall per domain |
|---|---|---|---|
| Participants | High | High | High |
| Predictors | High | Unclear | Unclear-to-High |
| Outcome | Low-to-Unclear | Unclear | Unclear |
| Analysis | High | — | High |
| **Overall** | **High** | **High** | **High risk of bias / high applicability concern** |

## 1. Participants

- **Development data:** 303 ZAS patients, one centre, all referred for
  angiography (`Cath` labels), prevalence 0.7129. This is a selected diagnostic
  cohort, not a screening or primary-care population.
- **External data:** 920 Heart Disease patients from four sites with different
  prevalence (0.3605-0.9350); Switzerland has only 8 normal patients. Only five
  features are shareable, and `typical_cp` / `stt` are not clinically equivalent
  across cohorts.
- **Judgement:** **High risk of bias** for development (small, single-centre,
  spectrum effect) and **High applicability concern** for broad CAD
  populations or other hospitals. The repeated-CV rows reuse the same 303
  patients; they do not create a new sample.

## 2. Predictors

- 54 effective features across four domains (demographic/risk factors,
  symptoms/exam, ECG, lab/echo); 34 numeric and 20 categorical; 77 encoded
  entries. All are available before angiography in the source data; `Cath`,
  `LAD`, `LCX` and `RCA` were dropped as label/leak columns in Stage 1.
- The constant `Exertional CP` is dropped inside the pipeline. The `Fmale` sex
  typo is fixed inside the pipeline (`value_fixes` exported for the demo).
- No predictor measurement-error or missingness-mechanism model was fitted.
  ZAS has no missing values, so imputation behaviour was only exercised in
  external/derived experiments.
- **Judgement:** **High risk of bias** mainly from overfitting potential: 216
  unique events for 54 predictors (~4 events per variable), with no sample-size
  calculation and many candidate one-hot columns. **Applicability concern:
  Unclear** because predictor definitions are specific to the ZAS tabular
  record and only five are approximately shareable with Heart Disease.
  Regularisation and nested CV mitigate but do not remove this risk.

## 3. Outcome

- CAD is defined as >=50% narrowing on angiography (`Cath` in ZAS; `num` in
  Heart Disease). The outcome is objective in the source files, but it is only
  ascertained in patients who underwent angiography, creating verification /
  referral bias. One ZAS row has `LAD=Stenotic` with `Cath=Normal`; `Cath` is
  kept as the label and the row is documented in `reports/audit.md`.
- In the external HD data, outcome/prevalence differences across sites may
  reflect different referral and label conventions rather than pure case mix.
- **Judgement:** **Low-to-Unclear risk of bias** (objective label, but
  ascertainment limited to the angiography-referred cohort); **Unclear
  applicability** outside this care pathway.

## 4. Analysis

**Strengths (low-risk elements):**

- Repeated 5-fold x 5-repeat outer CV (seed 42) with all data-dependent
  preprocessing, imputation, encoding, scaling, resampling and hyperparameter
  search fitted on training rows only. Stage 3 leakage audit shows SMOTE-first
  inflates mean AUC by +0.054 and is rejected; Stage 6b shows leaky SMOTE rows
  sit closer to test rows (median difference -0.065).
- Proper scoring (Brier, calibration slope/intercept, ECE) and patient-level
  bootstrap CIs (1,000 draws) accompany AUC; paired bootstrap and
  Nadeau-Bengio tests are reported; no winner is claimed when the paired
  difference CI contains 0.
- Honest rotating tier cutoffs and local conformal calibration are evaluated
  out-of-fold; the API risk intervals include coefficient uncertainty via 200
  bootstrap coefficient vectors.
- Subgroup metrics carry a conservative reliability rule (n<30 or fewer than
  30 in either class); three age/sex groups are flagged unreliable or have
  wide intervals.

**Weaknesses (high-risk elements):**

- **No independent external validation of the final all-data model.**
  Cross-hospital Stage 4/6b validation applies only to the shared core5/core5+STT
  models (AUC about 0.67), not to the 54-feature final LogReg. The final
  model's OOF calibrated AUC (0.9330), isotonic map, conformal `q_hat` and
  tier cutoffs all come from the same 303 patients.
- Final model tier counts are unstable for Low risk: **n=5**, 0% CAD, below
  the 30-patient reliability floor; the honest rotating-tier comparison gives
  Low n=44 with 15.9% CAD. Tier rates are descriptive bands without source CIs.
- Fold-local isotonic calibration is heavily saturated (57.8% of risks exactly
  0 or 1) with a poor slope of 0.213 [0.173, 0.280]. Cross-fitted isotonic
  (slope 0.801 [0.588, 1.082], 11.9% boundary) is better behaved but still
  shows boundary mass and was not selected as the Stage 5a primary display.
- 54 predictors for 216 events (~4 events per variable), no sample-size
  calculation, and repeated use of the same 303 patients across folds means
  internal CIs describe fold-to-fold variation, not new-patient uncertainty.
- Hyperparameters were selected on ROC-AUC, not on calibration or clinical
  utility; the 5:1 false-negative:false-positive cost ratio is an assumption,
  and no clinical utility or net-benefit decision-curve analysis was done.
- No clinician review, patient/public involvement or prospective study exists.

**Judgement:** **High risk of bias** and **High applicability concern**
overall. The protocol is leakage-controlled and unusually transparent for a
student project, but the small single-cohort development, uncertain
calibration, tiny final Low tier and absence of independent validation of the
54-feature model prevent a low-risk judgement.

## What would be needed to lower the risk

1. External, prospective validation of the exact final 54-feature model in a
   separate hospital cohort, with pre-specified thresholds and calibration.
2. A sample-size/events-per-variable plan and a simpler pre-specified feature
   set (for example the shared core5 model) if transportability matters.
3. A larger calibration cohort or a calibration method that avoids boundary
   saturation (cross-fitted isotonic or spline/Platt), with calibration
   reported as primary and uncertainty intervals.
4. Pre-registered cost assumptions, decision-curve analysis, clinician/patient
   review of prompts, and subgroup monitoring with adequate sample sizes.
