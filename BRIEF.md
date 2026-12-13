Research Brief: Trustworthy Multi-Domain Cardiac Risk Prediction (UCI-only)

How to use this file: paste the whole thing into any AI assistant and say: "Read this brief. Continue from Section 14 (Next steps). Ask me before changing any decision in Section 13." Everything needed to continue is here: the problem, the reasoning, the datasets (with links), the full workflow, the paper plan, and the open decisions.

0. About the author and working style
Backend software engineer (Python/FastAPI, Go). Strong on APIs and engineering, newer to clinical ML research.
Goal: write an original research paper by finding gaps in existing work and implementing what prior papers did not.
Working style: casual, direct, signal-dense. Explain the why behind recommendations, not only the how. No filler.
Data constraint: datasets from the UCI Machine Learning Repository only, tabular/CSV, no image processing.
1. One-paragraph summary

Build a leakage-controlled, calibrated, uncertainty-aware, explainable machine learning system that estimates the probability of coronary artery disease (CAD) from patient information spanning several clinical domains (demographics/history, symptoms and examination, ECG findings, lab and echo results). Output a 0-100% risk score, a Low/Moderate/High tier, an uncertainty flag, and plain-language explanations (SHAP), then validate it across sites and populations and compare it against statistical and ML baselines. The research contribution is the rigorous protocol (no leakage, proper validation, calibration, explanation checks), not just a higher accuracy number.

2. The problem statement (what the research must solve)
2.1 Models see only part of the patient

Different papers use different kinds of data: ECG signals, blood tests, imaging, lifestyle. Each model sees only a slice of the patient.
Solve: a multi-domain model that combines available patient information.
Hard rule: the domains must come from the same patients. You cannot merge unrelated ECG, blood test and scan datasets and call it multimodal.

2.2 Performance numbers are often inflated

Typical flaws: preprocessing, feature selection or SMOTE done before the train/test split (data leakage); one small split; no confidence intervals; no calibration. Solve: all preprocessing/selection/resampling fitted only inside training folds. Report Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, Brier score, calibration curves, confidence intervals.

2.3 Models are trained and tested on the same source

A model tested on a random slice of Hospital A may fail on Hospital B. Solve: a proper validation strategy:

Test	Purpose
Internal validation	Unseen data from the same source
External validation	Patients from another hospital/dataset
Cross-population validation	Different patient populations
Temporal validation	Later time period (not possible with the UCI data, see Section 11)

Also check: age groups, sex, disease subtypes, and recalibration if predictions are systematically too high or low.

2.4 Predictions are black boxes

Solve: (1) rank influential features, (2) explain how they influenced the prediction, (3) explain ECG/imaging regions when applicable, (4) give doctor-friendly explanations, (5) communicate uncertainty.
Important distinction (must appear in the paper): SHAP / Grad-CAM explain model behaviour, not the true medical cause of disease.

2.5 Systems stop at "at risk"

They do not suggest what to investigate next. Solve: a recommendation engine (rule-based, decision-support only) alongside the prediction.

2.6 Real-world readiness is ignored

Missing: bias across groups, privacy, transparency, reproducibility, public code, low-resource performance, workflow integration, clinician trust, prospective evaluation. Solve: a framework/checklist to evaluate the system beyond accuracy.

3. Reality check: what is and is not feasible with UCI only

Feasible

Multiple clinical domains recorded for the same patients (Z-Alizadeh Sani dataset has four domains per patient).
Cross-site validation (Heart Disease has four hospitals in four countries).
Leakage control, calibration, uncertainty, SHAP, subgroup analysis, baselines comparison.
A rule-based recommendation engine evaluated offline.

Not feasible (state as limitations, do not fake it)

No raw ECG waveforms or images on UCI, so no Grad-CAM and no deep ECG models. ECG-level explanation is limited to per-lead measurements (optional Arrhythmia dataset).
No temporal validation: the UCI datasets used have no calendar dates.
No Indian-population analysis: no suitable Indian cardiac dataset was found on UCI.
No prospective clinical study, no real clinician trust study unless you arrange it yourself.
No treatment-response or medication-adherence outcomes in these datasets.
"Risk" here = diagnostic probability of CAD now, not future event risk.

Key design consequence: the main task is CAD diagnosis, because it is the only outcome shared by the UCI datasets (both Z-Alizadeh Sani and Heart Disease define CAD by angiographic narrowing of at least 50%).

4. Datasets (all UCI, all CC BY 4.0)

Install: pip install ucimlrepo then from ucimlrepo import fetch_ucirepo

Role	Dataset	UCI id	Link	Key facts
Main training	Extension of Z-Alizadeh Sani	411	https://archive.ics.uci.edu/dataset/411	303 patients, 59 features in 4 groups (demographic, symptom/exam, ECG, lab+echo). No missing values. CAD = at least 50% narrowing. About 216 CAD vs 87 normal.
(alt. original)	Z-Alizadeh Sani	412	https://archive.ics.uci.edu/dataset/412/z+alizadeh+sani	Original version, 55 features, 303 patients.
External validation	Heart Disease (4 sites)	45	https://archive.ics.uci.edu/dataset/45/heart+disease	Cleveland (US) 303, Hungarian 294, Switzerland 123, VA Long Beach 200. 76 raw attributes, 14 normally used. Has missing values.
Cost-sensitive demo	Statlog (Heart)	145	https://archive.ics.uci.edu/dataset/145/statlog+heart	270 rows, 13 features, no missing. Suggested cost matrix: missing disease costs 5x a false alarm. Described as a similar form of the Heart Disease data, so possible overlap with Cleveland: do not use as independent validation.
Optional side study	Heart Failure Clinical Records	519	https://archive.ics.uci.edu/dataset/519/heart+failure+clinical+records	299 HF patients (Faisalabad, Pakistan), 11 features + time + DEATH_EVENT (96 deaths / 203 survivors). Use for a leakage/calibration audit.
Optional ECG-feature case	Arrhythmia	5	https://archive.ics.uci.edu/dataset/5/arrhythmia	452 patients, 279 ECG-derived attributes (per-lead widths/amplitudes), 16 classes, has missing values. Different patients from the other datasets.
Skip	Echocardiogram	38	https://archive.ics.uci.edu/dataset/38/echocardiogram	132 rows, but only about 74 have a usable 1-year outcome. Too small.

Heart Disease class counts per site (angiographic label 0 = <50% narrowing; 1-4 = disease):

Site	Normal (0)	Disease (1-4)
Cleveland	164	139
Hungarian	188	106
Switzerland	8	115
VA Long Beach	51	149

Prevalence differs hugely by site. This is a feature of the study: it creates a natural calibration-shift and recalibration experiment.

4.1 Label-leakage traps (check these first)
Z-Alizadeh extension: columns LAD, LCX, RCA and the Cath result are the diagnosis (CAD occurs when at least one artery is stenotic). The dataset notes say to keep only one of them and drop the rest. For a prediction model, drop all four.
Heart Disease raw 76 attributes: attributes 59-68 are vessel-level angiography columns (lmt, ladprox, laddist, etc.) that reveal the label. Use the 14-attribute processed version or drop them.
Heart Failure Clinical Records: time (follow-up days) leaks the outcome. Drop it for prediction; analyse its effect separately as an audit.
Statlog Heart may duplicate Cleveland rows. Never train on one and "validate" on the other.
5. Research questions and hypotheses
RQ1. How much do ECG, lab and echo domains add over demographics + symptoms alone? (Compare domain-ablated models.)
RQ2. How much do reported-style pipelines (leakage, SMOTE before split) inflate performance versus a leakage-controlled pipeline on the same data?
RQ3. Do models trained on one population (Iran, Z-Alizadeh) transfer to others (US/Hungary/Switzerland, Heart Disease) in discrimination and calibration, and does recalibration fix it?
RQ4. Are SHAP-based explanations stable across folds, sites and models, and do they pass faithfulness sanity checks?
RQ5. Can uncertainty (conformal prediction) flag cases likely to be wrong, and does coverage hold across subgroups?

Candidate contribution statement: "A leakage-controlled, calibrated, uncertainty-aware multi-domain CAD risk model with cross-site validation and explanation-faithfulness testing."

6. Prior work and the gaps this paper targets

Key evidence (links):

Reviews found risk-prediction models for heart failure mostly had bias concerns due to lack of validation and calibration; only 11 of 58 had low risk of bias. https://pmc.ncbi.nlm.nih.gov/articles/PMC6961879
ML vs statistical models: ML had no significant advantage, and ML technical pitfalls were more serious. https://pmc.ncbi.nlm.nih.gov/articles/PMC9020815
Oversampling before cross-validation inflated AUC by up to 0.34 (radiomics study, same logic applies). https://www.nature.com/articles/s41598-024-62585-z
REFORMS reporting standards (leakage module). https://arxiv.org/pdf/2308.07832
Comment paper showing data leakage inflating CVD results (SMOTE-ENN + kNN): https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12842384/
ML clinical prediction practical guide (leakage, nested CV, small-sample variance): https://arxiv.org/pdf/2006.15069
Systematic review of ML on HF datasets (gaps section): https://link.springer.com/article/10.1007/s41060-021-00300-1
Existing multimodal cross-population work (so you must differentiate): https://doi.org/10.1016/j.ijci.2026.100003 (five cohorts, reported external AUC 0.89-0.92)
Temporal shift lowers performance (multimodal ECG model, AUC 0.715 on latest 10%): https://formative.jmir.org/2026/1/e80815/PDF
Dataset papers: Z-Alizadeh feature-selection example https://arxiv.org/pdf/2108.08292 ; HF Clinical Records origin https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5519051/ and Chicco & Jurman https://doi.org/10.1186/s12911-020-1023-5 ; imbalance/SMOTE on HF https://pmc.ncbi.nlm.nih.gov/articles/PMC10739972

Gaps to fill (verify each against the literature before claiming novelty):

Leakage/resampling audit: same data, correct vs incorrect pipeline, quantified inflation.
Calibration and recalibration across sites (rarely reported).
Explanation stability and faithfulness (rarely evaluated).
Small-sample uncertainty: repeated CV, bootstrap CIs, conformal prediction.
Subgroup performance (age, sex, site).
Domain-level contribution (what ECG/lab/echo add) with proper protocol.

Literature search tips: Google Scholar queries such as "Z-Alizadeh Sani" "data leakage", "Z-Alizadeh Sani" calibration, "Z-Alizadeh Sani" SHAP, "heart disease" UCI "leave-one-site-out", and "Cited by" on the Z-Alizadeh and Heart Disease dataset papers. Build a comparison table: paper, year, dataset, split used, SMOTE placement, calibration yes/no, CI yes/no, external validation yes/no, explainability yes/no.

7. Proposed solution (architecture)
Patient features (grouped by domain)
   ├─ Demographics + history
   ├─ Symptoms + examination
   ├─ ECG findings
   └─ Lab + echo
          │
   Preprocessing (fit inside training folds only)
          │
   Models:  per-domain models  ──►  fusion (stacking)   vs   single all-feature model
          │
   Calibration  ──►  probability 0-100%  ──►  Low / Moderate / High tier
          │
   Uncertainty (bootstrap/ensemble + conformal) ──► "needs review" flag
          │
   Explainability (SHAP, per-patient + per-domain)
          │
   Recommendation engine (rule-based prompts, decision support only)
          │
   Validation suite (internal, cross-site, cross-population, subgroups, recalibration)

Two model families are always compared:

Shared-feature model: uses only features present in both Z-Alizadeh and Heart Disease, so it can be externally validated.
Full multi-domain model: uses all four Z-Alizadeh domains, validated internally only. The performance gap = what the extra domains add.
8. Detailed workflow (step by step)
Step 0: Setup

Repo layout:

project/
  data/raw/            # never edited
  data/processed/
  notebooks/           # 01_download, 02_audit, 03_eda, 04_models, 05_validation, 06_xai
  src/                 # data.py, features.py, pipelines.py, cv.py, calibration.py,
                       # uncertainty.py, explain.py, recommend.py, metrics.py
  configs/             # seeds, hyperparameter grids, tier thresholds
  reports/figures/
  api/                 # optional FastAPI demo
  README.md

Fix random seeds. Log library versions. Keep raw files untouched.

Step 1: Download
python
from ucimlrepo import fetch_ucirepo
zas = fetch_ucirepo(id=411)       # Z-Alizadeh Sani extension
hd  = fetch_ucirepo(id=45)        # Heart Disease (4 sites; check the site info in the raw files)
X, y = zas.data.features, zas.data.targets
print(zas.variables)              # use this to confirm exact column names and groups

Heart Disease site labels may require reading the four raw files (cleveland.data, hungarian.data, switzerland.data, long-beach-va.data) from the UCI "Dataset Files" section so each row keeps its site. Save everything to data/raw/.

Step 2: Audit and leakage removal
Check shape, dtypes, duplicates, missing values, class balance.
Drop LAD, LCX, RCA, Cath from Z-Alizadeh features (target is CAD vs Normal).
Heart Disease: binarize num (0 = normal, 1-4 = disease), keep the 14 standard attributes, drop vessel columns.
Check Statlog vs Cleveland for duplicate rows before ever using both.
Write down every column's group (demographic / symptom / ECG / lab+echo) in configs/feature_groups.yaml.

Z-Alizadeh groups (verify names with .variables): demographics/history (age, sex, BMI, diabetes, hypertension, smoking, family history, etc.), symptoms/exam (BP, pulse, chest pain types, dyspnea, murmurs, etc.), ECG (Q wave, ST elevation, ST depression, T inversion, LVH, poor R progression, rhythm), lab+echo (FBS, creatinine, lipids, blood counts, EF, regional wall motion abnormality, valvular disease).

Step 3: EDA

Class balance, distributions by outcome, correlation heatmap, skew checks, per-site prevalence in Heart Disease, feature ranges (reuse as API validation bounds later). Document what is clean (Z-Alizadeh has no missing values) and do not invent problems.

Step 4: Feature alignment for external validation

Build the shared-feature set between Z-Alizadeh and Heart Disease. Likely candidates: age, sex, resting blood pressure, fasting blood sugar (binarize Z-Alizadeh FBS at >120 mg/dL to match), chest pain (typical vs not), and ECG ST findings. Caution: definitions differ (e.g., Heart Disease oldpeak is exercise-induced ST depression, Z-Alizadeh ST depression is a resting-ECG flag; total cholesterol vs LDL/HDL/TG). Only keep features that mean the same thing. Raw Heart Disease also has diabetes/hypertension/smoking/family-history attributes with many missing values. If the shared set ends up with fewer than about 5 usable features, say so honestly: the external validation will then be weak, and the paper should report it as such.

Step 5: Splitting and validation protocol
Z-Alizadeh (303 rows): repeated stratified nested CV (e.g., outer 5-fold x 5 repeats, inner 3-5 fold for tuning). Small data means no single holdout is reliable.
Cross-site (Heart Disease): leave-one-site-out: train on three sites, test on the fourth. Report per site and pooled.
Cross-population: train shared-feature model on Z-Alizadeh, test zero-shot on each Heart Disease site; and reverse.
Recalibration experiment: for a target site, recalibrate on a small labelled portion (e.g., 20%) and test on the rest. Show before/after calibration.
Hold out nothing that is later used for tuning. Thresholds and tier cut-offs are chosen from out-of-fold predictions only.
Step 6: Preprocessing (always inside the CV pipeline)

sklearn Pipeline + ColumnTransformer: imputation (median/mode, plus missingness indicators where missing is common, e.g., Heart Disease), scaling (for logistic regression/SVM only), encoding. Resampling (SMOTE) only as an ablation, inside folds via imblearn.pipeline.Pipeline.

Step 7: Models
Statistical baselines: logistic regression (L2/elastic net), optionally a simple additive risk score.
ML: Random Forest, XGBoost or LightGBM, SVM.
Multi-domain fusion: train one model per domain group, then stack their out-of-fold probabilities with a logistic regression meta-model. Compare with a single model on all features.
Domain ablation (RQ1): demographics+symptoms only, +ECG, +lab/echo, all.
Leakage audit (RQ2): run the same models with (a) correct in-fold pipeline and (b) the common wrong pipeline (SMOTE/selection before the split). Report the inflation in AUC/accuracy with confidence intervals.
Select models on nested-CV performance only.
Step 8: Calibration and risk tiers
Calibrate with isotonic regression or Platt scaling (CalibratedClassifierCV, or a calibration split inside each training fold).
Show a 0-100 score = calibrated probability x 100.
Define Low / Moderate / High cut-offs before looking at test data, from out-of-fold predictions, using clinical logic: High = threshold giving high sensitivity (use the Statlog idea that missing disease costs about 5x a false alarm); Low = threshold with high negative predictive value; Moderate = between.
Validate tiers: report observed disease rate per tier (it should rise from Low to High).
Metrics: calibration slope and intercept, ECE, Brier score, reliability curves.
Step 9: Uncertainty
Bootstrap or seed-ensemble to get an interval around each risk score.
Split conformal prediction (using a calibration set) to produce prediction sets: {CAD}, {Normal}, {both}, {none}. Output "uncertain, needs clinician review" when the set contains both classes.
Report empirical coverage overall and by subgroup (age band, sex, site).
Step 10: Explainability
SHAP: TreeExplainer for tree models, LinearExplainer for logistic regression. Provide global importance (mean |SHAP|), beeswarm plots, and per-patient waterfall plots.
Domain-level attribution: sum SHAP values per feature group, so you can say "lab/echo features drove this prediction more than symptoms".
Stability: rank correlation (Spearman) of mean |SHAP| across CV folds, seeds, models, and held-out sites.
Faithfulness / sanity checks: (a) deletion curve (remove top-SHAP features, performance should drop faster than random removal), (b) label-shuffle check (explanations should degrade when labels are shuffled), (c) compare with permutation importance and logistic regression coefficients.
ECG-level explanation (optional): use the Arrhythmia dataset (per-lead measurements) in a separate case study; do not mix its patients with the other datasets.
Mandatory wording in the paper: attributions describe what drives this model's output; they are not evidence of biological causation.
Step 11: Subgroups and fairness

Report AUC, calibration, sensitivity/false-negative rate by sex, age bands, and site. Where a subgroup is small, show confidence intervals and say so. Test per-site recalibration.

Step 12: Recommendation engine (decision support only)

Rule-based, driven by tier + top contributing feature groups. It outputs prompts for the clinician, never treatment orders. Example format (illustrative, not clinically validated):

yaml
- when: {tier: High, top_factor_group: "ECG"}
  suggest: "Review ECG findings flagged as contributing; consider further cardiac evaluation per clinical judgement."
- when: {tier: Moderate, top_factor_group: "lab_echo"}
  suggest: "Review relevant lab and echo results; arrange follow-up per clinician assessment."
- when: {uncertain: true}
  suggest: "Model is uncertain for this patient; rely on clinical assessment and consider additional testing."

Evaluate offline only: do suggestions faithfully match the flagged factors? (A clinician review of a small set of cases is a bonus if you can arrange it.) State clearly that clinical outcome impact was not tested.

Step 13: Clinical-readiness framework (checklist you apply and report)
Item	How to address
Reporting quality	TRIPOD+AI checklist
Risk of bias	PROBAST self-assessment
Leakage	REFORMS leakage checklist
Group consistency	Subgroup/site table (Step 11)
Low-resource use	CPU-only inference time, model size, performance with reduced feature set
Privacy	Public de-identified data only; no patient data in the repo; describe how real deployment would handle PHI
Transparency	Model card: intended use, limits, training data, metrics
Reproducibility	Seeds, configs, versions, Docker image, public code
Clinician trust	Small structured survey if ethics/time allow, otherwise future work
Prospective impact	Future work (state explicitly)
Step 14: Optional demo (plays to backend skills)

FastAPI service: POST /predict returns {risk_pct, tier, uncertain, interval, top_factors, group_contributions, suggestions}; GET /model-info returns metrics, thresholds, feature bounds. Frontend with sliders and a contribution chart. Clearly labelled "research prototype, not clinical advice".

Step 15: Optional side study (Heart Failure Clinical Records)

Same toolkit applied to HF mortality (299 patients): drop time, compare correct vs leaky pipelines, calibration, SHAP stability, and bootstrap CIs. A compact standalone result and a good sanity check for the protocol.

9. Evaluation checklist (report all)

Accuracy, Precision, Recall (sensitivity), Specificity, F1, ROC-AUC, PR-AUC, Brier score, calibration curve + slope/intercept + ECE, confusion matrix at the chosen threshold, bootstrap 95% confidence intervals for every headline metric, per-site and per-subgroup versions, conformal coverage, SHAP stability scores.

Statistical comparison of models: paired bootstrap or corrected resampled t-test over repeated CV; do not claim a winner from overlapping intervals.

10. Paper outline
Abstract: problem, protocol, key findings (inflation size, domain value, cross-site calibration, explanation stability).
Introduction: CAD/HF risk prediction, why single-domain models and weak validation are a problem, contributions.
Related work: summary table from the literature comparison (Section 6).
Data: the UCI datasets, label definitions, leakage traps, feature alignment.
Methods: pipeline, models, calibration, tiers, uncertainty, explainability, validation protocol.
Results: RQ1-RQ5, each with a table/figure.
Discussion: what generalizes, what does not, explanation caveats (model behaviour vs cause).
Limitations: no waveforms/images, no temporal validation, no Indian data, small samples, diagnostic not prognostic, no prospective testing.
Conclusion and future work: MIMIC-IV/PTB-XL/Zigong extension (below), prospective study.
Reproducibility statement: code link, seeds, configs, checklists.

Possible titles:

"Leakage-Controlled and Calibrated Multi-Domain Prediction of Coronary Artery Disease with Cross-Site Validation and Uncertainty Quantification"
"How Much Do Evaluation Choices Inflate Cardiac Risk Models? A Multi-Site Study on UCI Data"
11. Optional extension beyond UCI (only if you later relax the constraint)

These add true waveforms, linked records, and temporal splits. They require credentialed/restricted access.

MIMIC-IV + MIMIC-IV-ECG (about 800,000 ECGs, nearly 160,000 patients, linkable to clinical records; credentialed access): https://physionet.org/content/mimic-iv-ecg/ and https://physionet.org/content/mimiciv/
Zigong heart-failure cohort (2,008 patients, 168 variables, restricted access, China): https://physionet.org/content/heart-failure-zigong/
PTB-XL (21,799 ECGs, 18,869 patients, open access, folds respect patient identity): https://physionet.org/content/ptb-xl/ Suggested extended task: 28-day mortality in hospitalized heart failure, developed on MIMIC-IV with temporal split, externally validated on Zigong (tabular branch), with ECG encoder pretraining on PTB-XL and modality-dropout training so the model runs when ECG is missing. Start credentialing early because it takes time.
12. Lean plan (about 6-8 weeks)
Week	Deliverable
1	Repo, downloads, leak removal, audit, EDA, feature groups, shared-feature mapping
2	CV framework, baselines, domain ablations
3	Leakage-audit experiment (correct vs wrong pipelines), SMOTE ablation
4	Calibration, tiers, cross-site and cross-population validation, recalibration
5	Uncertainty (conformal), SHAP + stability + faithfulness checks, subgroups
6	Recommendation engine, readiness checklist, optional API demo
7-8	Figures/tables, paper draft, reproducibility package, limitations
13. Decisions already made (do not change without asking the author)
Datasets: UCI only; main = Z-Alizadeh Sani extension; external = Heart Disease (4 sites).
Main task: CAD diagnosis probability (not mortality, not future risk).
"Multimodal" = multi-domain tabular recorded for the same patients; no merging of different patients' rows.
No raw waveform/imaging models and no Grad-CAM (no such UCI data).
All preprocessing/selection/resampling inside training folds; thresholds and tiers chosen before test evaluation.
Recommendation engine = rule-based decision support, offline evaluation only.
Temporal validation and Indian-population analysis are declared limitations, not claimed.
SHAP explains the model, not disease causation (stated in the paper).
14. Next steps (start here)
Download the datasets with ucimlrepo, save raw files, print .variables for ids 411 and 45.
Remove label-leak columns (Section 4.1) and write feature_groups.yaml.
Build the shared-feature mapping table and check how many truly comparable features exist; report the count.
Implement the nested-CV pipeline with in-fold preprocessing and the baseline models.
Run the leakage-audit experiment and record the inflation numbers.
Continue through Steps 8-13.
15. Open questions for the author
Include the optional Heart Failure side study (Step 15) and the Arrhythmia ECG-feature case study, or keep the paper to CAD only?
Build the FastAPI demo, or keep it a pure research paper?
Target venue/format (journal vs conference)? This changes page limits and how much of the readiness framework to include.
Can you arrange even a small clinician review of explanations/recommendations? If yes, add a short evaluation section.
16. Glossary
CAD: coronary artery disease, here defined as at least 50% narrowing of a major artery on angiography.
Calibration: whether a predicted 30% risk corresponds to about 30% observed events.
Brier score: mean squared error of predicted probabilities (lower is better).
Conformal prediction: method giving prediction sets with a coverage guarantee, used to flag uncertain cases.
Data leakage: information from the test data influencing training (e.g., SMOTE or feature selection before splitting).
Leave-one-site-out: train on all sites but one, test on the held-out site.
SHAP: attribution method showing how each feature moved a prediction away from the average.
Recalibration: adjusting predicted probabilities for a new population/site.
TRIPOD+AI / PROBAST / REFORMS: reporting and risk-of-bias frameworks for prediction-model research.
17. Prompt to paste into another AI

I am writing a research paper using the brief above. Act as a careful research and ML engineering partner. Follow the decisions in Section 13 and do not invent datasets, results, or citations; if unsure, say so and tell me how to verify. Start with Section 14 step 1 and give me runnable Python code (scikit-learn, imbalanced-learn, XGBoost/LightGBM, SHAP, MAPIE or similar for conformal prediction) in small, testable pieces. Explain the reason behind each design choice in one or two sentences. After each step, tell me what result to check before moving on.