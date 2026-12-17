# REFORMS leakage checklist (self-assessment)

Reference: **REFORMS** (REporting standards For Machine learning in Science),
Kapoor et al. 2023/2024, with its data-leakage checklist for ML-based
science. This document records how leakage was prevented, tested and
documented in CARP through Stage 6. It is a self-assessment, not a
certification.

## 1. Scope

Leakage risks cover:

- train/test overlap and duplicate patients or rows;
- preprocessing, imputation, scaling, one-hot encoding and resampling fitted
  outside training folds;
- feature or model selection using test labels;
- hyperparameter tuning and threshold/tier/conformal calibration using test
  rows;
- explanation refits, local recalibration and evaluation metrics using test
  rows;
- label leakage (angiography columns, post-outcome information, target
  encoding);
- cross-cohort identity and site leakage, including reuse of duplicate datasets.

The project is cross-sectional tabular modelling with no time stamps, no
temporal split and no waveform/image inputs. Temporal leakage is therefore not
applicable; patient-level splitting and cohort separation are the relevant
axes.

## 2. Structural controls

| Control | Implementation | Evidence |
|---|---|---|
| Patient-level outer splits reused everywhere | `RepeatedStratifiedKFold(5 folds x 5 repeats, random_state=42)` from Stage 2; all Stage 6 parts load the same `splits` | `src/stage6_common.py`, `tests/test_stage6a.py` ... `test_stage6e.py`, `test_final_model.py` |
| All data-dependent steps inside the pipeline | drop `Exertional CP`, fix `Fmale`, median/mode imputation (indicators for shared features), `StandardScaler`, `OneHotEncoder(handle_unknown="ignore")`, model | `src/cv.py`, `src/shared.py`, `src/stage6b.py` |
| Raw data immutable | `src/data.py` refuses to overwrite `data/raw`; SHA-256 checked against `reports/versions.txt` at Stage 6 start and end | `reports/versions.txt`, `src/stage6_common.check_data_hashes` |
| Label/leak columns removed | `LAD`, `LCX`, `RCA`, `Cath` dropped in Stage 1 audit; HD `num` binarised only as outcome | `reports/audit.md`, `data/processed/*.csv` |
| No target-derived feature selection | No supervised selector is used in the primary models; Stage 3 deliberately runs a leaky `SelectKBest` variant only as a negative control | `src/stage3.py`, `reports/stage3_results.csv` |
| Hyperparameter search on training folds only | Inner `GridSearchCV(scoring="roc_auc")` inside each outer-train fold (`INNER_SPLITS=3` for Stage 6b/5a, 5 for Stage 4); final demo C=0.1 chosen by inner 3-fold CV on all 303 development rows | `src/cv.py`, `src/final_model.py` |
| Thresholds, tiers and conformal set not tuned on test rows | Tiers and `q_hat` fitted on cross-fitted OOF probabilities; honest rotating tiers and local conformal refit cutoffs on 4/5 or 20%-local training portions | Stage 5a, Stage 6e (`stage6e_tier_folds.csv`, `stage6e_conformal_site.csv`) |
| Explanations refit without test rows | SHAP cache splits each outer-train fold 75/25 (`random_state=SEED+split_index`) and fits only the 75% `fit_index`; `build_pipeline` leak guard fails if `fit()` sees test rows | `src/shap_cache.py`, `tests/test_stage6a.py`, `test_stage6c.py` |
| Deliberate leaky negative controls in tests | Every Stage 6 test suite includes a `LeakGuard` check that raises `LeakageDetected` when test rows are injected into `fit()`, plus a deliberately leaky control that must trigger it | `tests/conftest.py`, all `tests/test_stage6*.py`, `test_final_model.py` |
| External data never used for fitting the final model | ZAS-only training; Heart Disease used only for validation/recalibration/conformal site checks. Statlog (UCI 145) excluded as a possible Cleveland duplicate | README Stage 4/6b, `reports/shared_features.md`, `reports/audit.md` |
| Duplicate risk checked | HD has 2 within-site duplicate feature rows; no shared duplicates across sites; ZAS has 0 duplicates. Both HD duplicates stay in the row-level evaluation; the limitation is documented | `reports/audit.md` |
| Decision rules are deterministic, not learned from outcomes | `configs/recommendations.yaml` rules keyed on tier, top domain and conformal uncertainty; lint forbids drug/dose/procedure words | `src/recommend.py`, `reports/stage6f_lint.csv` |
| Seed discipline | Seed 42 everywhere: splits, models, bootstrap, calibration, conformal, SHAP; sample-size/bootstrap draws and `n_jobs=1` where required | `src/cv.py`, `src/stage6_common.py`, stage modules |

## 3. Empirical leakage audit results (Stage 3 and Stage 6b)

Stage 3 compares correct fold-local pipelines with deliberately wrong ones on
the same splits. Mean inflation across LogReg, RandomForest and XGBoost:

| wrong variant | ROC-AUC | Accuracy | Recall | F1 |
|---|---:|---:|---:|---:|
| `WRONG_SMOTE_FIRST` (SMOTE on all rows before split) | **+0.054** | +0.055 | -0.041 | +0.006 |
| `WRONG_SELECT_FIRST` (top-20 selection on all labels) | +0.001 | +0.008 | -0.010 | +0.004 |
| `WRONG_BOTH` | +0.044 | +0.037 | -0.050 | -0.011 |
| `SMOTE_IN_FOLDS` (valid sensitivity variant) | +0.008 | +0.016 | — | — |

Per-model SMOTE-first AUC inflation CIs are all above zero: LogReg +0.034
[0.001, 0.071], RandomForest +0.058 [0.026, 0.097], XGBoost +0.070 [0.033,
0.112]. The leaky SMOTE-first variants are scored on 432-row pools with 129
synthetic normal rows (50/50 test composition), which is itself a property of
the leaky protocol, not of the real cohort.

Stage 6b measures nearest-row distance between evaluation rows and training
rows (smaller = closer): correct fold fit median 5.233 [5.099, 5.395], correct
global real 5.225 [5.092, 5.369], wrong SMOTE-first all-train 5.005 [4.804,
5.153]. Paired differences: **-0.0649** [-0.1011, -0.0293] for wrong-all minus
correct-global, **-0.0171** [-0.0480, -0.0002] for within-fold SMOTE minus
correct-global, and 0.0000 for wrong-real minus correct-global. This
independently confirms that the forbidden SMOTE placement brings synthetic
rows closer to the test set; a valid within-fold SMOTE control remains much
closer to the correct distance.

## 4. Item-by-item checklist

| # | Leakage question | Status | Evidence / note |
|---|---|---|---|
| 1 | Are train, validation and test sets separated at the unit of independent observation (patient)? | Pass for evaluated models; caveat | Outer splits are patient-level (`RepeatedStratifiedKFold`), 303 unique IDs, one row per patient per repeat/fold. Repeated rows across repeats/folds reuse the same 303 patients, so CIs are fold-variation intervals, not new-sample estimates. |
| 2 | Are duplicates/overlaps checked within and across cohorts? | Pass with documented duplicates | ZAS 0 duplicates; HD 2 within-site duplicate feature rows kept and documented; Statlog not used. |
| 3 | Are all preprocessing steps fitted on training rows only? | Pass | Imputer, scaler, one-hot, constant-drop, sex-fix and shared-feature mapping inside sklearn pipelines; Stage 3 wrong variants fit global preprocessing only in the deliberately leaky arms. |
| 4 | Is resampling (e.g. SMOTE) applied inside training folds only? | Pass | Valid variant `SMOTE_IN_FOLDS` only; `WRONG_SMOTE_FIRST` inflation +0.054 AUC exposes the trap. |
| 5 | Is feature selection completed on training rows only? | Pass for primary models | No supervised feature selection in primary pipelines. Stage 3 `WRONG_SELECT_FIRST` was tested and was neutral here (+0.001 AUC, CI crosses zero), but remains forbidden in the protocol. |
| 6 | Is hyperparameter tuning kept inside the training folds? | Pass | Inner `GridSearchCV` inside outer training folds; final `C=0.1` chosen by inner CV on all 303 development rows. |
| 7 | Are thresholds, tiers, conformal quantiles and calibration fitted without test rows? | Pass in validated experiments | `q_hat` and tier cutoffs fitted on OOF or in-fold; Stage 6e rotates tier cutoffs and local conformal calibration (200 repeats of 20% local calibration) to check coverage honestly. The final demo export fits its isotonic/conformal/tier parameters on OOF development predictions, so it has no independent hold-out; this is documented as a limitation, not a hidden leak. |
| 8 | Are evaluation/explanation steps refit without test rows? | Pass | SHAP folds fit only a 75% subset of the outer training fold; deletion masks features at test time without retraining; shuffle and permutation refits use outer-train rows only. |
| 9 | Are outcome-derived columns excluded from predictors? | Pass | `Cath`, `LAD`, `LCX`, `RCA` dropped; only `target` kept for labels; HD `num` binarised only as outcome. |
| 10 | Is external validation data kept separate from training? | Pass for Stage 4/6b models; **gap** for final 54-feature demo model | HD is never used to fit the ZAS-trained models; Stage 4 models are trained on ZAS only. The final demo model is fit on all ZAS and has no external validation; cross-hospital numbers refer to the shared core5+STT model. |
| 11 | Are data provenance and versions tracked? | Pass | Official UCI static URLs, SHA-256 in `reports/versions.txt`, `requirements.lock`, Dockerfile, seed 42. |
| 12 | Are prompts/explanations free of leaked outcomes or causal claims? | Pass for lint/wording; not clinically reviewed | Forbidden-term lint passes 11/11 configured texts and catches the aspirin negative control; SHAP wording says "model uses / raises output", never causes disease. No clinician/patient review yet. |
| 13 | Is there residual leakage risk from small samples or repeated reuse? | **Known residual** | 303 patients, 54 predictors (~4 EPV), repeated CV across the same patients; internal CIs describe fold variation; subgroup and Swiss-site estimates are unstable/unreliable. |
| 14 | Did the label-shuffle negative control pass every check? | **No - partial failure** | Shuffled labels reduced AUC to about 0.5 (checks passed), but the SHAP ranking similarity checks failed (mean Spearman 0.548 LogReg and 0.567 RF vs a <0.5 target). This is reported as a failed check in `reports/stage6c_checks.csv`, and it weakens any claim that SHAP rankings are fully sensitive to label destruction. |

## 5. Verdict

The primary modelling protocol is **leakage-controlled**: fold-local
preprocessing and resampling, patient-level splits, label-column removal,
OOF calibration/conformal fitting, seeded determinism, and executable leak
guards with negative controls are all present and tested. The main residual
risks are (a) no independent external validation of the exact final 54-feature
model, (b) small-sample/repeated-patient uncertainty, and (c) the two failed
shuffle-ranking checks for SHAP. None of these should be described as resolved;
they are listed in `reports/probast.md`, `reports/model_card.md` and
`reports/stage6_final_report.md`.
