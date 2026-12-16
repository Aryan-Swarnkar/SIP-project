# Data provenance

Every result number on this page is loaded from the project's report files by
`site/build_data.py`, written to `site/data.js`, and bound into the HTML at
runtime. No result value is typed into `index.html`, `styles.css`, `app.js`,
`charts.js`, `charts2.js` or `interactions.js`.

The page is a static file. `data.js` is a classic script (`window.DATA = …`),
so `index.html` works when opened directly from disk and on GitHub Pages.

## Source shorthand

| Short name | File |
| --- | --- |
| S2 | `reports/stage2_results.csv` |
| S3 | `reports/stage3_results.csv` |
| S3I | `reports/stage3_inflation.csv` |
| S4 | `reports/stage4_results.csv` |
| S4R | `reports/stage4_recalibration.csv` |
| S5O | `reports/stage5_oof.csv` |
| S5C | `reports/stage5_conformal.csv` |
| SFD | `reports/shared_feature_direction.csv` |
| T | `configs/tiers.yaml` |
| SH | `reports/stage5b_shap_stability.csv` |
| SHD | `reports/stage5b_domain_share.csv` |
| V | `reports/versions.txt` |

Protocol constants are in `src/cv.py` (`N_SPLITS=5`, `N_REPEATS=5`,
`INNER_SPLITS=3`, `n_estimators=150` for the random forest), `src/stage2.py`
(`N_BOOTSTRAP=1000`, `THRESHOLD=0.5`), `src/stage4.py` (20% recalibration
holdout and 200 repeats), and `src/stage5a.py` (`ALPHA=0.10`). `build_data.py`
mirrors those constants where no report column carries them.

## Section-by-section mapping

### Page furniture

| Displayed number or label | Source |
| --- | --- |
| "95% CI" on result tables and charts | Interval level used by the report files; bootstrap method in `src/stage2.py` (1,000 patient-level resamples) |
| "50%" narrowing that defines CAD | Protocol definition in `README.md` and `src/audit.py`; bound through `protocol.narrowingPercent` |
| ZAS / Heart Disease UCI ids 411 and 45 | Dataset identifiers in the citation metadata; not results |
| "2026-12-12 23:00", "3.11.15", seed 42 | V: `captured_at`, `python`, `random_seed` |
| Package versions and data hashes | V: `packages:` and `data files` sections |

### Hero

| Displayed value | Source and rule |
| --- | --- |
| AUC 0.918, CI 0.885–0.947 | S2 row `feature_set=D_all`, `model=logreg`, `metric=roc_auc`: `value`, `ci_low`, `ci_high` |
| SMOTE-first inflation +0.054 | S3I rows `wrong_variant=WRONG_SMOTE_FIRST`, `metric=roc_auc`: mean of `inflation` across the three models |
| Range +0.034 to +0.070 | Same rows: min and max of `inflation` |
| Cross-hospital mean 0.618 | S4 rows `experiment=A`, `feature_set=core5`, `model=logreg`, target in Cleveland/Hungarian/Switzerland/VA: unweighted mean of `roc_auc` |
| Site range 0.575–0.645, 4 sites | Same rows: min/max `roc_auc` and row count |
| 303 patients · 54 features | S4 target `zas`: `n`; S2 `feature_set=D_all`: `n_features` |
| 920 patients · 4 sites | S4 target `pooled_hd`: `n`; count of site rows |

### Problem

| Displayed value | Source |
| --- | --- |
| 303 patients | S4 target `zas`: `n` |
| 5 outer folds, 5 repeats | Protocol constants; see above. Displayed through `protocol.outerFolds` and `protocol.repeats` |

### Data

| Displayed value | Source and rule |
| --- | --- |
| ZAS 303 / 216 / 87 / 71.3% | S4 target `zas`: `n`, `n_events`, `n_normals`, `observed_rate` |
| ZAS 2.5 CAD per normal | Derived: `n_events / n_normals` |
| HD 920 / 509 / 411 / 55.3% | S4 target `pooled_hd`: `n`, `n_events`, `n_normals`, `observed_rate` |
| HD 1.2 CAD per normal | Derived: `n_events / n_normals` |
| Fig. 1 bars and table: ZAS 71.3% (n 303), Cleveland 45.9% (n 303), Hungarian 36.1% (n 294), Switzerland 93.5% (n 123), VA 74.5% (n 200) | S4 target rows: `observed_rate`, `n`, `n_events`, `n_normals` |
| Switzerland 115 CAD / 8 normal | S4 target `switzerland`: `n_events`, `n_normals` |
| 54 features kept | S2 `feature_set=D_all`: `n_features` |
| Four dropped columns: LAD, LCX, RCA, Cath | `ZAS_LEAK_COLUMNS` in `src/audit.py`; also listed in `configs/feature_groups.yaml` |

### Method

| Displayed value | Source |
| --- | --- |
| 5 outer folds, 5 repeats, 3 inner folds | `src/cv.py` constants; `protocol` object |
| 150 trees | `src/cv.py` random-forest setting; `protocol.rfTrees` |
| Threshold 0.5 | `src/stage2.py`; `protocol.threshold` |
| 3 models | Distinct `model` values in S2, ordered LogReg → random forest → XGBoost |
| 8 metrics | Metric list in S2, fixed order ROC-AUC, PR-AUC, accuracy, precision, recall, specificity, F1, Brier |
| 95% patient-level bootstrap | Method in `src/stage2.py`; the report's CI columns |
| Fold diagram: 5 folds × 5 repeats | `protocol.outerFolds`, `protocol.repeats`; inner 3 from `protocol.innerFolds` |

### Results

| Displayed value | Source and rule |
| --- | --- |
| Table 1, 24 values with 24 intervals | S2 rows `feature_set=D_all`: keyed by `metric` and `model`; `value`, `ci_low`, `ci_high` |
| Fig. 3, 12 dots with 12 interval bars | S2 rows `metric=roc_auc`, all four feature sets and three models: `value`, `ci_low`, `ci_high` |
| Feature counts 30, 37, 47, 54 in the fallback table | S2 `n_features` for sets A, B, C, D |
| Set A average 0.887 | Derived: mean of the three set-A LogReg/RF/XGB `roc_auc` values |
| Shifts +0.014, +0.018, +0.023 | Derived: mean AUC of B/C/D minus mean AUC of A |
| Mean interval half-width 0.036 | Derived: mean of `(ci_high - ci_low) / 2` over the 12 ablation rows |

### Leakage audit

| Displayed value | Source and rule |
| --- | --- |
| Fig. 4, 15 values with 15 intervals | S3 rows for the selected `metric`; `value`, `ci_low`, `ci_high` keyed by `variant` and `model` |
| Table 2, 9 inflation values with 9 intervals | S3I rows for the selected `metric`; `inflation`, `ci_low`, `ci_high` keyed by `wrong_variant` and `model` |
| "Five ways", "three wrong" | Distinct S3 variants; `leaky` flag |
| "Reference", "valid sensitivity", "not an estimate" | S3 `leaky` flag and variant labels; the three `WRONG_*` rows are marked `INTENTIONALLY LEAKY, FOR AUDIT ONLY` |
| Caption ranges (0.000 to +0.070, +0.034 to +0.070, etc.) | Derived from S3I `inflation` for the selected metric, grouped by wrong variant |
| Correct baseline 0.918 [0.885, 0.947] | S3 row `variant=CORRECT`, `model=logreg`, selected metric = ROC-AUC; same values as S2 set D |
| "interval includes 0" | Derived: `ci_low <= 0 <= ci_high` on S3I |

### Cross-hospital

| Displayed value | Source and rule |
| --- | --- |
| Table 3, 25 univariate AUCs | SFD rows for `feature` in age/sex/sbp/high_fbs/typical_cp and the five cohorts: `auc`. No CI columns exist in this file. |
| "unreliable" | SFD `reliable = False` (Switzerland); S4 `auc_reliable = False` |
| "ZAS: higher → higher CAD" direction note | SFD ZAS row `direction` |
| Fig. 5 site AUCs: Cleveland 0.639 [0.579, 0.701], Hungarian 0.645 [0.582, 0.710], Switzerland 0.575 [0.280, 0.829], VA 0.613 [0.522, 0.702], pooled 0.670 [0.633, 0.707] | S4 `experiment=A`, `feature_set=core5`, `model=logreg`: `roc_auc`, `auc_ci_low`, `auc_ci_high` |
| Site mean 0.618 | Derived: unweighted mean of the four site AUCs |
| Excluding Switzerland 0.632 | Derived: mean of the three reliable site AUCs |
| Switzerland 8 normal patients | S4 target `switzerland`: `n_normals` |
| Fig. 6 bars and table: ZAS 93.9% / 44.6% (+49.3 pts), Cleveland 30.4% / 47.1% (−16.7), Hungarian 36.4% / 36.0% (+0.3), Switzerland 100.0% / 93.3% (+6.7), VA 62.5% / 75.0% (−12.5) | SFD `feature=typical_cp`: `rate_high`, `rate_low`, `rate_difference`, `n_high`, `n_low`, `auc`, `reliable` |
| n with / without chest pain: 164/139, 23/280, 11/283, 4/119, 8/192 | SFD typical_cp: `n_high`, `n_low` |
| Chest pain in 54.1% of ZAS, 5.0% of HD | Derived: ZAS `n_high/n`; HD sums of `n_high` and `n` over the four sites |
| Switzerland 4 patients with typical chest pain | SFD typical_cp row `n_high` |
| Fig. 7 before → after: Cleveland 60.6% → 46.0%, Hungarian 55.5% → 36.1%, Switzerland 60.0% → 93.9%, VA 65.7% → 74.4% | S4R `metric=mean_predicted`: `before_mean`, `after_mean`; site filters as above |
| Observed 45.9%, 36.1%, 93.5%, 74.5% | S4 `observed_rate` (the recalibration CSV repeats it) |
| Calibration fallback table: Brier before/after with intervals | S4R `metric=brier`: `before_mean`, `before_low`, `before_high`, `after_mean`, `after_low`, `after_high` |
| Gaps +14.7, +19.4, −33.5, −8.8 pts | Derived: before mean predicted minus observed rate |
| "largest absolute gap 0.4 points" | Derived from the after-minus-observed gaps across the four sites |
| 20% / 200 repeats | `src/stage4.py`; `protocol.recalibrationFraction`; `valid_repeats` in S4R (=200) |

### Tiers and uncertainty

| Displayed value | Source and rule |
| --- | --- |
| Tier cutoffs ≤ 0.106, 0.106–0.489, > 0.489 | T `low_cutoff`, `high_cutoff`, formatted to three decimals |
| Tier counts 34, 45, 224 | T `low_n`, `moderate_n`, `high_n` |
| Tier CAD rates 8.8%, 24.4%, 90.2% | T `low_rate`, `moderate_rate`, `high_rate` |
| "5 repeats" for cutoffs | S5O `repeat` distinct count; T `selected_on` |
| Coverage 92.4% [90.0, 94.7] | S5C overall: `coverage`, `coverage_ci_low`, `coverage_ci_high` |
| Both labels 21.7% [18.0, 25.4] | S5C overall: `uncertain_share`, `uncertain_ci_low`, `uncertain_ci_high` |
| Accuracy unambiguous 90.3%, all 85.7% | S5C overall: `accuracy_not_flagged`, `accuracy_all` |
| 90% target | S5C overall: `alpha` → 1 − alpha; `target_coverage` |
| Fig. 8 age bands 37.6% [29.3, 46.2], 26.7% [21.0, 32.6], 9.9% [6.2, 14.1] | S5C `subgroup_type=age_band`: `uncertain_share`, `uncertain_ci_low`, `uncertain_ci_high` |
| Age-band accuracy 84.5%, 93.2%, 90.0% | S5C age bands: `accuracy_not_flagged` |
| Plain-threshold accuracy 81.7% | S5C overall: `accuracy_all_base_threshold` |
| Overall 21.7% label in Fig. 8 | S5C overall `uncertain_share` |
| Conformal table: predictions 1,515 / 290 / 580 / 645 / 635 / 880, coverage, both labels, accuracy with intervals | S5C: `n_predictions`, `coverage*`, `uncertain*`, `accuracy_not_flagged*`, `accuracy_all` |
| Explorer risk 94.4%, tier, set, age band, true label | S5O: selected `repeat` → `p_calibrated`; `prediction_set`; `age_band`; `y_true`. Tier is derived from the patient's mean `p_calibrated` across all five repeats using T cutoffs. |
| Row id 000–302 | S5O `row_id`, described as a table position, not a patient identifier |
| 303 rows / 5 repeats | S5O distinct `row_id` and `repeat` counts |

### SHAP

| Displayed value | Source and rule |
| --- | --- |
| Fig. 10 top-10 mean absolute SHAP values and fold intervals | SH: selected model, top 10 by `rank_overall`: `mean_abs_shap`, `ci_low`, `ci_high`, `mean_rank` |
| Top-10 fold counts 25/25, 11/25, etc. | SH: `top10_count`, `n_folds` |
| "6 of the top 10 stayed in all 25 folds" | Derived: count of top-10 rows where `top10_count === n_folds` |
| Stability: pairwise Spearman 0.887 (range 0.777–0.964), top-10 overlap 0.618 | SH selected model: `pairwise_spearman_mean`, `_min`, `_max`, `top10_jaccard_mean` |
| Cross-model agreement 0.792, overlap 0.429 | SH: `cross_model_spearman`, `cross_model_top10_jaccard` (same values on both model rows) |
| Fig. 11 domain shares and intervals: LogReg 30.0% / 28.4% / 11.2% / 30.5%, RF 20.1% / 41.2% / 4.4% / 34.4% | SHD selected model: `mean_share`, `ci_low`, `ci_high` by `domain` |
| 25 folds | SH `n_folds`; source is 5 outer folds × 5 repeats |
| log-odds / probability scale | SH `shap_scale` |

### Limits, reproducibility and footer

| Displayed value | Source |
| --- | --- |
| Seed 42, Python 3.11.15, capture time, platform | V |
| Package versions | V `packages:` |
| SHA-256, bytes, shape for four data files | V `data files` |
| Repository URL, author names, mentor, citation text | `meta` in `build_data.py`; static project metadata, not results |
| "Not medical advice…" and unslop credit | `meta.disclaimer`, `meta.credit` |

## Derived values and display rounding

These are computed in `site/build_data.py` or the chart layer, not copied from
a single column:

- Hero inflation mean, min and max.
- Cross-hospital unweighted site mean, site min/max, reliable-site mean.
- Cohort CAD-to-normal ratios.
- Ablation model means, shifts from set A, and mean CI half-width.
- Leakage caption ranges and "interval includes 0".
- Chest-pain prevalence shares and rate differences (the difference is also a
  source column; the prevalence shares are derived).
- Calibration before/after gaps and the largest gap.
- Patient tier from mean OOF probability; explorer falls back to repeat 1.
- SHAP "top-10 in all folds" count.
- Axis tick labels in every figure are generated from the plotted scale and are
  not data claims.

Formatting: AUC/metrics use three decimals; percentages use one decimal (some
axis or protocol labels use zero); tier cutoffs use three decimals; counts use
thousands separators in long tables. Rounding can make hand recomputation of a
difference differ in the last digit.

## Values that have no source interval

- Tier observed-CAD rates: `configs/tiers.yaml` has no confidence intervals.
  The page says so and points to the conformal table for uncertainty.
- Shared-feature univariate AUCs: SFD has `auc` but no CI columns. The page
  labels the table a direction check and says Fig. 5 carries the model CIs.
- Exact cohort counts and prevalence: census values, not estimates.
- Protocol constants: fixed settings, not measurements.
- SHAP "top-10 folds" counts are fold tallies, not confidence intervals.

## Uncertainties and interpretation limits

- ZAS is a single centre with 303 patients. All baseline intervals reflect that
  size; they are not a substitute for external data.
- Switzerland has 115 CAD and 8 normal patients. Its AUC (0.575 [0.280, 0.829]),
  calibration and chest-pain result are marked unreliable throughout.
- The cross-hospital test is a domain-shift stress test, not external
  validation: the five shared columns are recorded differently across cohorts.
- The shared-feature table is univariate and has no intervals. It is a
  direction check, not a model comparison.
- Recalibration is fitted on 20% of the target cohort and repeated 200 times.
  It corrects the average level for that site; it does not create a new
  externally validated model.
- Tier bands are descriptive, have no CIs, and are not treatment thresholds.
  The low tier has 34 patients.
- Conformal coverage is marginal: 90% on average, not guaranteed within every
  age or sex subgroup. The youngest band has the highest uncertain share.
- SHAP is associational. Correlated features share credit; LogReg and random
  forest rank features differently. It shows what the model uses, not what
  causes CAD.
- Ablation shifts are smaller than the average CI half-width, so the full model
  is not a demonstrated improvement over symptoms alone.
- Leakage-audit variant scores are inflation measurements, not performance
  estimates. The score with select-before-split barely moves, but the selection
  still saw every label.
- Patient rows are out-of-fold predictions repeated five times. Row ids are
  table positions, not patient identifiers.

## Hidden-section behaviour

No section is hidden in the current build: `build_data.py` reports
`missing: none`, and all 13 availability flags are true.

If a source file is absent, the matching flag becomes false. `app.js` hides the
section, its nav link, and any element with `data-requires` that names the
missing block. Nothing is replaced with a placeholder or a typed-in number.

| Flag | Required source | What hides |
| --- | --- | --- |
| `hero` | S2, S3I, S4 | Hero strip numbers |
| `baseline`, `ablation` | S2 | Results tables and Fig. 3 |
| `leakage` | S3 (inflation table also needs S3I) | Audit figure and tables |
| `external`, `shared` | S4 / SFD | Hospital charts and shared table |
| `recalibration` | S4R | Fig. 7 and its table |
| `tiers` | T | Tier table |
| `conformal` | S5C | Coverage table and Fig. 8 |
| `patients` | S5O, T, S5C | Explorer |
| `shap` | SH, SHD | Explanations section |
| `repro` | V | Versions and checksum tables |
| `cohorts` | S4 | Data counts and Fig. 1 |

## Unslop process applied

Direction: a warm-paper lab notebook with near-black ink and one ECG-red pen;
exact, a little clinical, not cold. The signature is a thin ECG trace that
appears once in the hero and nowhere else as decoration.

1. **Spacing.** 4px-based spacing tokens, clamped section rhythm, aligned
   numeric columns, consistent row gaps, stacked mobile tables, and 76px scroll
   padding so anchor targets clear the sticky nav.
2. **Color.** One warm neutral ramp (`--paper`, `--sheet`, ink, muted) and one
   red accent. No gradients, glows, colored shadows or washes. Measured text
   contrast: muted 5.96:1, ink-secondary 8.45:1, accent 5.99:1, ink 15.6:1.
3. **Icons.** No emoji, icon library or decorative SVGs. Chart markers are data
   symbols with text labels; the only decorative line drawing is the ECG
   signature.
4. **Copy.** Sentence case, short declaratives, specific numbers, no hype, no
   exclamation marks, no stock AI phrasing. Caveats sit next to the claim they
   limit. Leaky rows say "not an estimate" instead of being quietly styled.
5. **Type.** Source Serif 4 for display, IBM Plex Sans for body and figures.
   Two main weights, sentence case, tabular figures, no italic emphasis, no
   oversized or tightly tracked headings.
6. **Layout.** Asymmetric hero with the three headline results as a ledger;
   full-width tables and figures; one-column mobile flow at 390px; sticky slim
   nav with a disclosure menu. No cards-inside-cards and no centered stack of
   everything.
7. **Details.** Hairline rules, sharp edges, quiet hover/focus states, visible
   2px focus rings, direct labels, table fallbacks, source notes, and a clear
   separation between valid and deliberately leaky results.
8. **Visuals.** No generated or stock imagery. Every chart is hand-built inline
   SVG from `DATA`, with real text axes, one accent, direct labels, and
   `<title>`/`<desc>` plus an HTML table fallback. The hero visual is the
   project's own result strip, not decoration.
9. **Motion.** Two one-time motions only: the hero ECG draw (520ms) and leakage
   dots settling (320ms), both under 600ms. No loops, parallax, hover scaling
   or transition-all. `prefers-reduced-motion` removes both and sets the ECG
   dash offset to zero.

## Verification

- `python site/build_data.py` → 158,401-byte `data.js`, all 13 blocks available,
  `missing: none`.
- `node --check` passes on `app.js`, `charts.js`, `charts2.js` and
  `interactions.js`.
- Browser QA at 1440px and 390px: 84 data bindings, none unresolved; no
  `undefined` or `NaN`; no console or page errors; `scrollWidth` equals
  `innerWidth` at both widths; all tables and charts render.
- Skip link is the first Tab stop; focus ring is visible. Mobile menu closes on
  anchor click and `#data` lands at 76px.
- Reduced-motion check: ECG `animation: none`, dash offset `0px`, dot animation
  `none`.
- Changes are uncommitted; no report or model output was modified by the site
  build.
