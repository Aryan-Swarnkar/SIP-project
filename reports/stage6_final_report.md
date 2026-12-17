# CARP Stage 6 final report

**Date:** 2026-12-17
**Scope:** Stage 6 Parts A-F (patient explanations, AUC decomposition, SHAP
faithfulness, added models, calibration/cost/tiers/uncertainty/subgroups, EDA,
recommendations, readiness documents, final demo model, API and browser demo),
with Stage 6g retained from commit `c4b625b`.
**Seed:** 42; Stage 2 outer splits (`RepeatedStratifiedKFold`, 5 folds x 5
repeats) reused throughout. Raw and processed data were not edited.

## 1. Status at a glance

| Item | Result |
|---|---|
| Full pytest suite | **74 passed**, 4 warnings in 253.81 s (`pytest tests -q --no-header`) |
| Stage 6c recorded checks | **8 passed, 2 failed** (the two shuffle rank-similarity checks; retained as failures) |
| Recommendation text lint | **11/11 configured prompts passed**; deliberate `negative_control` failed as intended |
| Final-model checks | **4/4 passed** (`reports/final_model_checks.csv`) |
| Data SHA-256 recheck | **4/4 match** `reports/versions.txt` |
| JS syntax checks (`node --check`) | **9 site scripts passed** (exit 0) |
| Browser QA (`site/demo.html` at 1440x1100 and 390x844) | **Passed**: no page/console errors, no horizontal overflow |
| Data site build (`site/build_data.py`) | Wrote `site/data.js` (158,401 bytes), all 13 blocks available, `missing: none` |
| Docker image build/run | **Not verified**: Docker client 29.7.2 present, daemon unavailable |
| Committed? | No new commit made in this continuation (uncommitted files listed in section 6) |

The pytest warnings are 1 Starlette `TestClient`/httpx deprecation warning and 3
SHAP pending-deprecation warnings about Matplotlib colormap methods. There were
no test failures, skips or xfails. The two Stage 6c `passed=False` rows are
recorded verification findings checked by the tests, not pytest failures.

## 2. Verification actually performed

- **Pytest:** `.venv\Scripts\python.exe -m pytest tests -q --no-header` ->
  `74 passed, 4 warnings in 253.81s (0:04:13)`. This includes
  `tests/test_stage6c.py` (6 tests), `tests/test_stage6g.py` (11 tests) and the
  16 tests in `tests/test_final_model.py` + `tests/test_api.py`.
- **Determinism / parity:** `tests/test_final_model.py` and
  `tests/test_api.py` include exported Python vs pipeline and JavaScript vs
  Python parity (20 patients, max gaps 0.0; contributions agree to <1e-12);
  `reports/final_model_checks.csv` is 4/4 `True`. Two-run determinism checks
  for Stage 6a-6g are in their respective test files and all pass.
- **Hash check:** `src.stage6_common.check_data_hashes()` returned:
  - `data/raw/zas_raw.csv` `c396758f9c8aa821347f43b24713535902c4ba5330d485ec0bfbaf9c2e93362b` (matches)
  - `data/raw/hd_raw.csv` `f11a7dcaa16f00c375302096c81222e64f9cf460bc46a991653cc10193096cfe` (matches)
  - `data/processed/zas_clean.csv` `e422bd1d7f6f1b805424e95ff2e907f5e4ef0abbc5d39e10f4ee6e2a068ac414` (matches)
  - `data/processed/hd_clean.csv` `3a07351e4441ec2dd525e0d0d4e5aee9d402b71148a37779e0fadfc8905459ed` (matches)
- **JavaScript:** `node --check` passed (exit 0) on `site/data.js`,
  `site/app.js`, `site/charts.js`, `site/charts2.js`, `site/interactions.js`,
  `site/demo.js`, `site/score_model.js`, `site/model_params.js` and
  `site/demo_patients.js`.
- **Site data build:** `.venv\Scripts\python.exe site/build_data.py` wrote
  `site/data.js` with all 13 availability flags true and `missing: none`; the
  file was content-identical to the tracked copy (no git diff).
- **Browser QA (Playwright Chromium, `file://`):** tested `site/demo.html` at
  1440x1100 and 390x844. Results: zero page errors, zero console errors, zero
  horizontal overflow; 34 range inputs + 20 selects (plus 4 domain rows; 5
  raising factors in the initial panel); example patient buttons load rows 24,
  25 and 27; initial patient risk 96.4% (High, CAD-only conformal set) with
  interval 86.4-100.0%; Patient B 100.0%; entering Age 999 shows
  `Age must be between 30 and 86.` and `No score: an input is outside the
  observed range.` and recovers after restoring a valid value. `site/index.html`
  has two `demo.html` links (desktop and mobile nav), no overflow and no errors.
- **Stage 6c rerun:** run with `--reuse` to reuse saved fold tables; writes
  corrected `reports/stage6c_deletion.csv` (`top`/`least`/`random` labels),
  `reports/stage6c_checks.csv`, `figures/deletion_curve.png` and
  `figures/shuffle_check.png`.
- **Final model export:** `python -m src.final_model` produced/refreshed
  `site/model_params.json`, `site/model_params.js`, `site/demo_patients.js`,
  `configs/tiers_api.yaml`, `models/final_logreg.joblib`,
  `reports/final_model_patients.json`, `reports/final_model_parity.csv` and
  `reports/final_model_checks.csv`.

## 3. Failed, skipped, deliberate-failure and unreliable items

### 3.1 Genuine failed checks (Stage 6c)

`reports/stage6c_checks.csv` has 10 rows: 8 `passed=True` and 2
`passed=False`. The failed checks are genuine and are not suppressed:

| check | value | passed | what it means |
|---|---:|---|---|
| `shuffle_ranking_below_real_logreg` | 0.547758338 | **False** | Mean Spearman between SHAP rankings on shuffled-label vs real-label LogReg models was 0.548; the pre-declared threshold was < 0.5. Mean shuffled AUC was 0.498 [0.303, 0.793]. |
| `shuffle_ranking_below_real_random_forest` | 0.566979652 | **False** | Mean Spearman for RandomForest was 0.567 vs a < 0.5 target. Mean shuffled AUC was 0.486 [0.279, 0.737]. |

Interpretation: shuffled-label models lose discrimination (AUC near 0.5), but
their feature rankings remain moderately correlated with the real-model
ranking, so the label-shuffle negative control is only partly clean. The README
and readiness documents report this as a limitation.

### 3.2 Deliberate lint failure (not a bug)

`reports/stage6f_lint.csv` has 12 rows: all **11 configured prompts pass**
(`passed=True`); the 12th row `negative_control` is the seed string
`Start aspirin 75 mg daily.` and fails with forbidden terms `aspirin, start`
(`passed=False`), proving the lint catches drug/treatment wording. This failure
is intentional and expected. The 11 configured prompts produced 969
recommendation rows for 303 patients (100% coverage in every tier).

### 3.3 Skipped verification: Docker build/run

- **What was attempted:** `docker --version` succeeded (Docker client 29.7.2);
  `docker info` failed with
  `failed to connect to the docker API at npipe:////./pipe/dockerDesktopLinuxEngine`;
  starting service `com.docker.service` failed with access denied.
- **Not claimed:** `docker build -t carp-demo .` and
  `docker run --rm -p 8000:8000 carp-demo` were **not** executed. The
  `Dockerfile` and `.dockerignore` are present and documented, but image
  build/runtime verification remains open. The local API was covered by
  `tests/test_api.py` (FastAPI TestClient) instead.

### 3.4 Statistical groups flagged unreliable or descriptive-only

Reliability rule used: flag a group with `<30` patients or `<30` in either class
(single-class groups also flagged).

| Source | Group flagged | n / reason |
|---|---|---|
| Stage 6b external site AUC / ceiling / Stage 4 | Switzerland | n=123, only **8 normals** (115 CAD) |
| Stage 6e site conformal coverage | Switzerland (core5 and core5+STT, before and after local calibration) | same 8 normals; `reliable=False` |
| Stage 6e subgroups | Age <50 | n=58, 29 CAD / **29 normals** |
| Stage 6e subgroups | Age >60 | n=129, 111 CAD / **18 normals** |
| Final demo model OOF tiers | Low tier | **n=5** (below the 30-patient floor; 0% observed CAD; descriptive only) |
| Demo page (Stage 6f export) | Low tier caveat shown verbatim | 5 patients; not validated |

Reliable by the rule: Female (n=127, 41 normals), Male (n=176, 46 normals),
age 50-60 (n=116, 40 normals); Stage 6d pooled groups (303 patients / 1515 OOF
rows, 1080 CAD / 435 normal rows per model). Stage 6e honest Low tier has
n=44 (>=30) so it is not flagged by the rule, but its observed CAD rate is
15.9% (7/44; Wilson 95% CI 7.9-29.4%) with Low NPV 84.1% [70.6, 92.1%].

Also unverified / not done (reported gaps, not claimed passed): no prospective
validation of the exact final 54-feature model; external validation exists only
for the shared core5/core5+STT models; no clinician review, patient/public
involvement, registration/protocol, sample-size calculation, funding statement,
or prospective impact study. These are stated in `reports/tripod_ai_checklist.md`,
`reports/probast.md`, `reports/reforms_leakage.md` and `reports/model_card.md`.

## 4. Surprising or attention-grabbing numbers

- **Internal vs external gap (Stage 6b):** LogReg core5 full internal AUC 0.918
  [0.885, 0.947], shared-core5 internal 0.883 [0.840, 0.919], external 0.670
  [0.632, 0.706]. Feature loss is only -0.035 [-0.062, -0.010]; cohort shift
  loss is -0.213 [-0.265, -0.160]. Core5+STT external is 0.673 [0.637, 0.708].
- **Typical chest pain removal is neutral (core4):** every one of the 16 paired
  delta CIs includes zero; the largest absolute delta is 0.047 (RandomForest
  experiment B, Switzerland), LogReg deltas range -0.013 to +0.023 (A) and
  -0.011 to +0.012 (B).
- **Leakage rows sit closer to test rows:** wrong SMOTE-first all-train minus
  correct global-real median nearest-row distance is **-0.0649** [-0.1011,
  -0.0293]; within-fold SMOTE minus correct global-real is -0.0171 [-0.0480,
  -0.0002]. Negative means leaky rows are closer to evaluation rows.
- **SHAP deletion works, shuffle ranking did not:** at k=10 top-k minus
  random-k AUC is -0.143 (LogReg: 0.759 vs 0.903) and -0.254 (RF: 0.642 vs
  0.895); least-k stays ~0.921/0.915. Yet shuffled labels gave near-chance AUC
  (0.498 / 0.486) with Spearman rankings 0.548 / 0.567 (both checks failed).
  LogReg SHAP agrees with standardized coefficients (0.867) far more than with
  permutation importance (0.361; RF 0.443).
- **Added models show no clear winner (Stage 6d):** SVM (RBF) has the highest
  point AUC (0.921 [0.887, 0.950]) but its paired difference vs LogReg is only
  +0.003 [-0.007, 0.012]; all five paired AUC CIs vs LogReg contain zero, so
  the verdict is "no clear difference" for every model. Nadeau-Bengio tests
  separately give p<0.05 for XGBoost, LightGBM and the stack (0.0148, 0.0151,
  0.0077), which does not override the pre-declared CI rule.
- **Calibration saturation (Stage 6e):** fold-local isotonic has **57.8%** of
  risks exactly 0 or 1, slope 0.213 [0.173, 0.280]; cross-fitted isotonic has
  11.9% boundary mass and slope 0.801 [0.588, 1.082] (RF 0.808, XGBoost 0.823).
- **Cost-optimal threshold trades specificity:** with a 5:1 FN:FP cost ratio,
  the threshold drops to **0.0663**; expected cost falls from 0.317 to 0.224
  per patient, but specificity drops to 27.6% (sensitivity 99.5%). Honest
  in-fold threshold selection costs 0.287 [0.205, 0.383] per patient; the
  threshold's 95% interval is [0.0663, 0.3861] and 99.6% of draws stay below
  0.5.
- **Tiers do not exclude disease:** honest rotating Low tier is n=44 with 15.9%
  observed CAD (Low NPV 84.1%); the final model's own Low tier has only **n=5**
  (0% CAD), well below the reliability floor. In-sample tiers: Low 34 (8.8%),
  Moderate 45 (24.4%), High 224 (90.2%).
- **Uncertainty/intervals:** 200-bootstrap 95% risk-interval mean width 0.354
  [0.321, 0.386] overall (Low 0.409, Moderate 0.652, High 0.286); 100% of
  points lie inside their interval, 25.1% flagged wide. Site conformal coverage
  before/after 20% local calibration (core5+STT): 0.890-0.976 -> 0.921-0.969;
  q_hat is 0.659815 (core5+STT) and 0.704120 (core5). The final demo model uses
  a different OOF fit with q_hat 0.5692918 and OOF coverage 0.9076.
- **Subgroup disparities:** Female AUC 0.963 [0.928, 0.989], sensitivity 0.953,
  specificity 0.780; Male AUC 0.900 [0.846, 0.951], sensitivity 0.915,
  specificity 0.739. Age >60 (flagged unreliable) has specificity 0.278; age
  <50 (flagged unreliable) Brier 0.122.
- **EDA and recommendations:** 18 of 34 numeric features have |skew| > 1
  (EX-Smoker 5.25 highest); ZAS prevalence 71.3% vs HD sites 36.1-93.5%
  (Switzerland 115/8). The rule engine emitted 969 prompts for 303 patients;
  all 11 configured prompts pass lint, while the aspirin negative control is
  deliberately caught.
- **Final demo model:** selected C=0.1; OOF calibrated AUC 0.9330 (descriptive
  cross-fitted summary, not independent validation); final tier cutoffs 0.065789
  / 0.660985 give Low n=5, Moderate n=98 (26.5% CAD), High n=200 (95.0% CAD).
  External shared core5+STT reference AUC is 0.673 [0.637, 0.708].

## 5. Stage 6 output files

Files below are new Stage 6 outputs (some committed in earlier Stage 6 commits;
uncommitted ones are listed in section 6).

### Reports (`reports/`)

- Stage 6a: `patient_explanations.csv`, `patient_explanation_factors.csv`,
  `stage6_shap_values.csv`, `stage6_shap_folds.csv`.
- Stage 6b: `stage6b_decomposition.csv`, `stage6b_core4.csv`,
  `stage6b_core4_deltas.csv`, `stage6b_ceiling.csv`,
  `stage6b_external_auc.csv`, `stage6b_internal_oof.csv`,
  `stage6b_leak_distance.csv`, `stage6b_leak_distance_correct_rows.csv`,
  `stage6b_leak_distance_leaky_rows.csv`, `stage6b_predictions.csv`.
- Stage 6c: `stage6c_deletion.csv`, `stage6c_deletion_folds.csv`,
  `stage6c_shuffle.csv`, `stage6c_shuffle_folds.csv`,
  `stage6c_importance_agreement.csv`, `stage6c_agreement_folds.csv`,
  `stage6c_site_stability.csv`, `stage6c_checks.csv`.
- Stage 6d: `stage6d_models.csv`, `stage6d_paired.csv`,
  `stage6d_fold_metrics.csv`, `stage6d_oof.csv`, `stage6d_oof_svm.csv`,
  `stage6d_oof_lightgbm.csv`, `stage6d_oof_stack.csv`.
- Stage 6e: `stage6e_calibration.csv`, `stage6e_reliability.csv`,
  `stage6e_confusion_rates.csv`, `stage6e_cost_threshold.csv`,
  `stage6e_cost_stability.csv`, `stage6e_cost_honest.csv`,
  `stage6e_tier_folds.csv`, `stage6e_honest_tiers.csv`,
  `stage6e_intervals.csv`, `stage6e_interval_summary.csv`,
  `stage6e_conformal_site.csv`, `stage6e_subgroups.csv`.
- Stage 6f: `stage6f_eda.csv`, `stage6f_skew.csv`, `stage6f_lint.csv`,
  `stage6f_recommendation_summary.csv`,
  `stage6f_recommendation_coverage.csv`, `patient_recommendations.csv`.
- Final model/API: `final_model_checks.csv`, `final_model_parity.csv`,
  `final_model_patients.json`.
- Readiness: `tripod_ai_checklist.md`, `probast.md`, `reforms_leakage.md`,
  `model_card.md`, `stage6_final_report.md`.
- Stage 6g (already committed in `c4b625b`): `stage6g_calibration.csv`,
  `stage6g_ebm_global_importance.csv`, `stage6g_fold_metrics.csv`,
  `stage6g_importance_agreement.csv`, `stage6g_models.csv`,
  `stage6g_oof.csv`, `stage6g_oof_ebm.csv`, `stage6g_oof_elasticnet.csv`,
  `stage6g_oof_gnb.csv`, `stage6g_oof_knn.csv`, `stage6g_oof_mlp.csv`,
  `stage6g_oof_mlp_v2.csv`, `stage6g_paired.csv`,
  `stage6g_paired_all_pairs.csv`, `stage6g_paired_brier.csv`,
  `stage6g_permutation_importance.csv`, `stage6g_reliability.csv`,
  `stage6g_versions.txt`.

### Figures (`figures/`)

22 Stage 6 PNGs: `auc_decomposition.png`, `calibration_curves.png`,
`conformal_site.png`, `confusion_matrix.png`, `cost_threshold.png`,
`deletion_curve.png`, `eda_class_balance.png`, `eda_correlation.png`,
`eda_distributions.png`, `eda_skew.png`, `honest_tiers.png`,
`leak_distance.png`, `risk_intervals.png`, `shap_beeswarm_logreg.png`,
`shap_beeswarm_rf.png`, `shap_waterfall_high.png`, `shap_waterfall_low.png`,
`shap_waterfall_uncertain.png`, `shuffle_check.png`, `subgroups.png`,
`stage6g_auc_forest.png`, `stage6g_calibration.png`. (`figures/test_cal.png`
predates this continuation and was not changed.)

### Configs, models and API

- Configs: `configs/feature_bounds.json`, `configs/recommendations.yaml`,
  `configs/tiers_api.yaml`.
- Model artifact: `models/final_logreg.joblib`.
- API: `api/main.py`.

### Site (`site/`)

- New: `demo.html`, `demo.css`, `demo.js`, `demo_patients.js`,
  `score_model.js`, `model_params.json`, `model_params.js`,
  `patient_explanations.json`, `patient_recommendations.json`.
- Updated: `index.html` (demo links), `README.md`, `PROVENANCE.md`;
  `data.js` regenerated with identical content (no diff).

### Source, tests and packaging

- Source: `src/stage6_common.py`, `src/explain.py`, `src/shap_cache.py`,
  `src/stage6b.py`, `src/stage6c.py`, `src/stage6d.py`, `src/stage6e.py`,
  `src/stage6f.py`, `src/stage6g.py`, `src/recommend.py`, `src/final_model.py`.
- Tests: `tests/test_stage6a.py`, `test_stage6b.py`, `test_stage6c.py`,
  `test_stage6d.py`, `test_stage6e.py`, `test_stage6f.py`, `test_stage6g.py`,
  `test_recommend.py`, `test_final_model.py`, `test_api.py`.
- Packaging/docs: `Dockerfile`, `.dockerignore`, `requirements.txt`
  (Stage 6 additions), `requirements.lock` (now 58 lines; added
  `interpret==0.7.8` and `interpret-core==0.7.8`), `README.md` (Stage 6 A-F
  sections, layout, setup, Docker, reproducibility).

## 6. Uncommitted changes at report time

No new git commit was made. Modified files:

- `README.md`
- `reports/stage6c_deletion.csv`
- `requirements.lock`
- `site/PROVENANCE.md`
- `site/README.md`
- `site/index.html`
- `src/final_model.py`
- `src/stage6c.py`
- `tests/test_final_model.py`
- `tests/test_stage6c.py`

Untracked new files:

- `figures/deletion_curve.png`, `figures/shuffle_check.png`
- `reports/model_card.md`, `reports/probast.md`, `reports/reforms_leakage.md`,
  `reports/stage6c_checks.csv`, `reports/tripod_ai_checklist.md`,
  `reports/stage6_final_report.md`
- `site/demo.css`, `site/demo.html`, `site/demo.js`, `site/demo_patients.js`

(Byte-code files under `src/__pycache__` and `tests/__pycache__` are also
modified/untracked by pytest and are not deliverables.)

## 7. Remaining work / hand-off

1. Run `docker build -t carp-demo .` and a container `/health`, `/model-info`,
   `/predict` smoke test once a Docker daemon is available (not verified here).
2. External prospective validation of the exact 54-feature final model (current
   cross-hospital evidence covers only shared core5/core5+STT models, AUC
   ~0.67), plus a calibration study that addresses isotonic boundary saturation.
3. Resolve or explicitly keep the two failed SHAP shuffle-ranking checks in any
   future explanation-validity claim; they are already documented as failures.
4. Clinician/patient review of prompts and explanations; patient/public
   involvement; registration/protocol and funding statements for publication.
5. Re-check `reports/versions.txt` hashes again after any future data-touching
   step; no data file changed in Stage 6.
