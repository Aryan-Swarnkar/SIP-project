# CARP research demo site

This folder is a static, one-page research demo for the leakage-safe CAD risk
project. It is plain HTML, CSS and JavaScript. There is no framework, package
manager step, backend or chart library.

The page reads one generated file, `data.js`. Every reported result on the page
comes from that file. The file is generated from the project's existing report
CSVs by `site/build_data.py`; the HTML does not carry measured values.

## Files

| File | Purpose |
| --- | --- |
| `index.html` | Page structure and copy |
| `styles.css` | Paper/ink visual system, layout, responsive rules |
| `data.js` | Generated data payload (`window.DATA`) |
| `build_data.py` | Reads `reports/` and `configs/`, writes `data.js` |
| `app.js` | Binds data, builds tables and the repeat/explorer UI |
| `charts.js` | Inline SVG charts: prevalence, ablation, leakage, site AUC |
| `charts2.js` | Inline SVG charts: chest pain, calibration, age, SHAP |
| `interactions.js` | Chart captions, metric/model toggles, patient slip |
| `PROVENANCE.md` | Per-section source mapping, derived values, caveats and hidden-section rules |

## Rebuild the data

Run from the repository root:

```sh
python site/build_data.py
```

The project virtual environment already has the dependencies:

```powershell
.venv\Scripts\python.exe site\build_data.py
```

The script reads:

- `reports/stage2_results.csv`
- `reports/stage3_results.csv`
- `reports/stage3_inflation.csv`
- `reports/stage4_results.csv`
- `reports/stage4_recalibration.csv`
- `reports/stage5_oof.csv`
- `reports/stage5_conformal.csv`
- `reports/shared_feature_direction.csv`
- `reports/versions.txt`
- `configs/tiers.yaml`
- `reports/stage5b_shap_stability.csv` and
  `reports/stage5b_domain_share.csv` when present

It writes `site/data.js` deterministically. Do not edit `data.js` by hand.

If an optional report is missing, the matching table, chart or section is hidden
at load time instead of showing an empty placeholder. The SHAP section is hidden
when the Stage 5b files are absent.

## Open locally

Double-click `site/index.html`, or open it directly in a browser:

```text
file:///C:/path/to/CARP/site/index.html
```

`data.js` is a classic script and `app.js` does not use `fetch` or ES modules, so
no local server is needed. The fonts load from Google Fonts when the machine is
online; the page falls back to the system serif and sans stacks offline.

## Publish on GitHub Pages

1. Commit the `site/` folder, including the generated `site/data.js`.
2. In the repository, open **Settings → Pages**.
3. Under **Build and deployment**, choose **Deploy from a branch**.
4. Select the `main` branch and the `/site` folder, then save.
5. The site appears at `https://<user>.github.io/<repository>/` after the first
   deployment finishes.

All paths in the site are relative, so the same folder works locally, at a
project Pages URL, or under a custom domain. There is no build step on Pages.

## Numbers and sources

`build_data.py` is the only place where report values enter the page. It also
computes the derived values that are shown directly:

- the unweighted mean of the four cross-hospital site AUCs;
- the mean and range of the SMOTE-first inflation values;
- the model-averaged ablation shifts;
- the count of evaluable patients in each calibration tier.

Confidence intervals are kept beside point estimates throughout. Switzerland's
cross-hospital result is present but marked unreliable because that cohort has
only eight normal patients. The page does not present it as a stable estimate.

The site is a research demo for a student project. It is not medical advice and
not a diagnostic tool.
