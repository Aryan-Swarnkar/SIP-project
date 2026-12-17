# TRIPOD+AI self-assessment checklist

Reference: Collins et al., **TRIPOD+AI statement** (BMJ 2024;385:e078378), the
reporting guideline for prediction-model studies using regression or machine
learning. Item numbering below follows the seven TRIPOD+AI sections (items
1-27); wording is paraphrased and mapped to this repository's actual outputs.
This is a self-assessment, not an external audit.

Legend: **Reported** = documented in the repository; **Partial** = some
information exists but a required element is missing or only informal;
**Not done** = no such work exists.

| # | Section / item | Status | Where it is reported (or what is missing) |
|---|---|---|---|
| 1 | Title: identify as a prediction-model study, model type, intended use and target population | Partial | README title/Stage 6f describe the model and use; there is no manuscript title page. |
| 2 | Abstract: structured summary of methods, results and limitations | Not done | No manuscript abstract written; README is the full report. |
| 3 | Background: rationale for developing the model | Reported | README intro and `BRIEF.md`; repo problem statement. |
| 4 | Objectives: intended use, population, outcome and timing | Reported | README Stage 6f, `reports/model_card.md` sections 1-2. |
| 5 | Data sources: cohorts, recruitment/setting, dates | Partial | ZAS (UCI 411, 303 patients) and HD (UCI 45, 920 across 4 sites) documented in README/`reports/audit.md`; study dates and recruitment details are not in the UCI files. |
| 6 | Eligibility and data preparation / cleaning | Reported | `reports/audit.md`, README Stage 1, `src/audit.py`; data-raw hashes in `reports/versions.txt`. |
| 7 | Outcome: definition, ascertainment, time horizon | Reported | CAD = >=50% angiographic narrowing, `reports/audit.md`; HD labels mapped from `num`. One ZAS row with discordant LAD/Cath is documented and kept with `Cath` as label. |
| 8 | Predictors: definition, measurement and availability | Reported | `configs/feature_groups.yaml`, `configs/feature_bounds.json`, README Stage 6f; 54 effective features (55 mapped incl. constant `Exertional CP`). |
| 9 | Sample size: justification, events per variable | **Not done** | No formal sample-size calculation. Limitation: 303 patients, 216 events, 54 predictors (~4 events per variable). |
| 10 | Missing data: mechanisms and handling | Partial | Missingness described in `reports/audit.md`; in-fold median/mode imputation used. No formal missingness-mechanism analysis; ZAS has no missing values. |
| 11 | Data preprocessing: transformations, resampling, leakage control | Reported | `src/cv.py`, `src/stage3.py`, README Stage 3 and Stage 6b leak-distance tables; all preprocessing inside training folds, SMOTE tests reported separately. |
| 12 | Model development: type, selection, hyperparameters, internal validation | Reported | Stage 2 nested CV (LogReg/RF/XGBoost), Stage 6d added models, Stage 6g more models; grid searches in `src/cv.py` and fold tables. |
| 13 | Model performance: discrimination, calibration, thresholds, uncertainty | Reported | README Stages 2, 4, 5a, 6d, 6e; `reports/stage2_results.csv`, `stage4_results.csv`, `stage6d_models.csv`, `stage6e_calibration.csv`, `stage6e_conformal_site.csv`; 1,000-draw patient bootstrap CIs and 5x5 repeated CV. |
| 14 | Model fairness: subgroup performance | Partial | Stage 6e sex and age-band AUC/calibration/sensitivity/specificity/Brier with reliability flags; no intersectional analysis, no race/ethnicity available, and <50/>60 age bands flagged unreliable. |
| 15 | Model updating / recalibration | Reported | Stage 4 site recalibration (20% holdout, 200 repeats); Stage 6e local conformal calibration before/after 20% local data. |
| 16 | Open science: code, data, analysis plan / registration | Partial | Code, configs, hashes, seed 42, `requirements.lock`, Dockerfile and tests are in the repository; no preregistered protocol or analysis-plan registration. |
| 17 | Participants: flow, numbers, baseline characteristics | Reported | README Stage 6f EDA; `reports/audit.md`, `reports/stage6f_eda.csv`; missingness and class balance documented. |
| 18 | Model development results: selected hyperparameters and coefficients | Reported | `reports/stage2_results.csv` / fold `best_params`; final exported coefficients in `site/model_params.json` and `models/final_logreg.joblib`; final C=0.1. |
| 19 | Performance results: internal and external validation | Reported | Internal: README Stage 6d table (LogReg AUC 0.918 [0.885, 0.947]); external: Stage 4 shared core5+STT AUC 0.673 [0.636, 0.711] (Stage 6b patient bootstrap [0.637, 0.708]); calibration and cost tables in Stage 6e. |
| 20 | Fairness results | Partial | README Stage 6e subgroup table and `reports/stage6e_subgroups.csv`; reliability flags applied; small subgroups and missing protected attributes limit conclusions. |
| 21 | Model updating results | Reported | README Stage 4 recalibration and Stage 6e conformal coverage before/after local calibration. |
| 22 | Discussion: interpretation against prior evidence | Partial | README Stage 5-6 summaries and limitations; no systematic literature review or formal comparison to published CAD models. |
| 23 | Discussion: limitations | Reported | README Stage 6 summaries, limitations in every Stage 6g section, `reports/model_card.md` section 6, `reports/probast.md`. |
| 24 | Discussion: implications for practice and future research | Reported | README Stage 6f summary, model card, `reports/probast.md`; prospective/clinical utility work explicitly deferred. |
| 25 | Registration and protocol | **Not done** | No study registration or protocol registration. |
| 26 | Funding, competing interests and role of funders | **Not done** | No funding statement or competing-interest declaration (student project); should be added for any publication. |
| 27 | Patient and public involvement, data/code availability, conflicts | Partial | Code and derived reports are in the repository; no patient/public involvement or clinician survey was conducted. UCI data are public. |

## Overall assessment

- **Strengths:** transparent data lineage and SHA-256 anchors, leakage-audited
  pipelines, nested/repeated CV, patient-level bootstrap CIs, calibration and
  conformal uncertainty, subgroup reliability flags, open code/tests and a
  working demo with a clear research-prototype disclaimer.
- **Main reporting gaps:** no sample-size justification (item 9), no abstract
  or manuscript (item 2), no registration/protocol (item 25), no funding or
  competing-interest statement (item 26), and only partial fairness and
  patient/public involvement reporting (items 14, 20, 27).
- **Readiness verdict:** suitable as a transparent student research prototype
  and reproducibility package; **not** ready for clinical use or a clinical
  effectiveness claim. See `reports/probast.md` for the risk-of-bias
  judgement and `reports/reforms_leakage.md` for the leakage checklist.
