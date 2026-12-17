"""Final demo model tests: independent scoring, calibration, tiers, leak guard."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.isotonic import IsotonicRegression

from src import final_model
from src.stage6_common import (
    REPORTS,
    conformal_qhat,
    conformal_set,
    select_tier_pair,
)
from tests.conftest import LeakGuard, LeakageDetected


def load_params() -> dict:
    return json.loads(open("site/model_params.json", encoding="utf-8").read())


def patient_table() -> pd.DataFrame:
    stage5 = pd.read_csv(REPORTS / "stage5_oof.csv")
    return (
        stage5.groupby("row_id", as_index=False)
        .agg(y=("y_true", "first"), p=("p_uncalibrated", "mean"))
        .sort_values("row_id")
        .reset_index(drop=True)
    )


def independent_score(params: dict, patient: dict) -> tuple[float, float]:
    logit = float(params["intercept"])
    for item in params["preprocessing"]["numeric"]:
        value = patient.get(item["name"])
        if value is None or (isinstance(value, float) and not math.isfinite(value)):
            value = item["median"]
        scaled = (float(value) - float(item["mean"])) / float(item["scale"])
        logit += float(params["coefficient_map"].get(item["name"], 0.0)) * scaled
    for item in params["preprocessing"]["categorical"]:
        value = patient.get(item["name"])
        if value is None:
            value = item["mode"]
        value = str(value)
        value = params.get("value_fixes", {}).get(item["name"], {}).get(value, value)
        for category in item["categories"]:
            indicator = 1.0 if value == category else 0.0
            coefficient = float(params["coefficient_map"].get(f"{item['name']}_{category}", 0.0))
            logit += coefficient * indicator
    raw = 1.0 / (1.0 + math.exp(-logit))
    calibrated = float(
        np.interp(raw, params["isotonic"]["x"], params["isotonic"]["y"])
    )
    return raw, calibrated


def test_exported_scorer_matches_independent_arithmetic():
    params = load_params()
    payload = json.loads(open("reports/final_model_patients.json", encoding="utf-8").read())
    assert payload["n"] == 20
    for record in payload["patients"][:5]:
        patient = {key: value for key, value in record.items() if key != "row_id"}
        raw, calibrated = independent_score(params, patient)
        assert abs(raw - final_model.score_raw(params, patient)) < 1e-12
        assert abs(calibrated - final_model.score_calibrated(params, patient)) < 1e-12
        low, high = final_model.score_interval(params, patient)
        assert 0.0 <= low <= high <= 1.0
        # Fmale is the raw-data spelling; it must score exactly like Female.
        if patient.get("Sex") == "Fmale":
            fixed = {**patient, "Sex": "Female"}
            assert final_model.score_raw(params, patient) == final_model.score_raw(params, fixed)


def test_javascript_contributions_match_python(tmp_path):
    params = load_params()
    payload = json.loads(open("reports/final_model_patients.json", encoding="utf-8").read())
    score_path = str(Path("site/score_model.js").resolve()).replace("\\", "/")
    script = tmp_path / "contrib_parity.js"
    script.write_text(
        f"""
const fs = require('fs');
require({json.dumps(score_path)});
const params = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const payload = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
const out = payload.patients.map((record) => {{
  const patient = Object.assign({{}}, record);
  const rowId = patient.row_id;
  delete patient.row_id;
  return {{row_id: rowId, rows: globalThis.CARP_SCORE.contributions(params, patient)}};
}});
fs.writeFileSync(process.argv[4], JSON.stringify(out));
""",
        encoding="utf-8",
    )
    output = tmp_path / "contrib_scores.json"
    subprocess.run(
        ["node", str(script), "site/model_params.json", "reports/final_model_patients.json", str(output)],
        check=True,
    )
    js_rows = {
        int(item["row_id"]): {row["feature"]: float(row["contribution"]) for row in item["rows"]}
        for item in json.loads(output.read_text(encoding="utf-8"))
    }
    for record in payload["patients"]:
        patient = dict(record)
        row_id = int(patient.pop("row_id"))
        python_rows = {
            row["feature"]: float(row["contribution"])
            for row in final_model.patient_contributions(params, patient)
        }
        assert set(python_rows) == set(js_rows[row_id])
        for feature, value in python_rows.items():
            assert abs(value - js_rows[row_id][feature]) < 1e-12


def test_parity_and_javascript_gaps_are_within_tolerance():
    parity = pd.read_csv(REPORTS / "final_model_parity.csv")
    checks = pd.read_csv(REPORTS / "final_model_checks.csv").set_index("check")
    assert len(parity) == 20
    assert parity["row_id"].is_unique
    assert parity["raw_gap"].max() <= 1e-6
    assert parity["calibrated_gap"].max() <= 1e-6
    assert parity["js_gap"].max() <= 1e-6
    assert parity["python_js_gap"].max() <= 1e-6
    assert bool(checks.loc["python_exported_vs_pipeline_raw_max", "passed"])
    assert bool(checks.loc["javascript_vs_python_calibrated_max", "passed"])
    assert float(checks.loc["n_parity_patients", "value"]) == 20


def test_calibration_conformal_and_tiers_recomputed_from_oof():
    params = load_params()
    patient = patient_table()
    y = patient["y"].to_numpy(dtype=int)
    p = patient["p"].to_numpy(dtype=float)

    isotonic = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    isotonic.fit(p, y)
    calibrated = np.clip(isotonic.predict(p), 0.0, 1.0)
    assert np.allclose(isotonic.X_thresholds_, params["isotonic"]["x"], atol=1e-12)
    assert np.allclose(isotonic.y_thresholds_, params["isotonic"]["y"], atol=1e-12)

    scores = np.where(y == 1, 1.0 - p, p)
    q_hat = conformal_qhat(scores, alpha=0.1)
    assert abs(q_hat - float(params["conformal"]["q_hat"])) < 1e-12
    sets, uncertain = conformal_set(p, q_hat)
    covered = np.array(
        [
            label == "both"
            or (label == "CAD" and true == 1)
            or (label == "Normal" and true == 0)
            for label, true in zip(sets, y)
        ]
    )
    assert abs(covered.mean() - float(params["oof_conformal_coverage"])) < 1e-12
    assert 0.0 <= uncertain.mean() <= 1.0

    tier_frame = pd.DataFrame({"row_id": patient["row_id"], "y": y, "p": calibrated})
    low_cutoff, high_cutoff, selection = select_tier_pair(tier_frame)
    config = yaml.safe_load(open("configs/tiers_api.yaml", encoding="utf-8"))
    assert abs(low_cutoff - float(config["low_cutoff"])) < 1e-12
    assert abs(high_cutoff - float(config["high_cutoff"])) < 1e-12
    assert selection == config["selection"]
    assert abs(low_cutoff - float(params["tiers"]["low_cutoff"])) < 1e-12
    assert abs(high_cutoff - float(params["tiers"]["high_cutoff"])) < 1e-12


def test_final_model_is_all_303_zas_only_and_reports_stage_anchors():
    params = load_params()
    assert params["model"] == "LogReg"
    assert params["feature_set"] == "D_all"
    assert int(params["n_train"]) == 303
    assert abs(float(params["best_c"]) - 0.1) < 1e-12
    assert params["bounds"]["n_rows"] == 303
    assert params["bounds"]["source"].startswith("data/processed/zas_clean.csv")

    stage2 = pd.read_csv(REPORTS / "stage2_results.csv")
    stage2_row = stage2[
        (stage2["feature_set"] == "D_all")
        & (stage2["model"] == "logreg")
        & (stage2["metric"] == "roc_auc")
    ].iloc[0]
    assert abs(params["cv_metrics"]["roc_auc"]["value"] - stage2_row["value"]) < 1e-12
    assert abs(params["cv_metrics"]["roc_auc"]["ci_low"] - stage2_row["ci_low"]) < 1e-12

    stage4 = pd.read_csv(REPORTS / "stage4_results.csv")
    external = stage4[
        (stage4["experiment"] == "A")
        & (stage4["feature_set"] == "core5_stt")
        & (stage4["model"] == "logreg")
        & (stage4["target"] == "pooled_hd")
    ].iloc[0]
    assert abs(params["external_core5_stt_auc"]["value"] - external["roc_auc"]) < 1e-6


def test_final_search_leak_guard_and_negative_control(monkeypatch, zas):
    X, y, _ = zas
    sentinel = int(len(X) + 41)
    original = final_model.build_pipeline

    def guarded(name, frame):
        return LeakGuard(original(name, frame).steps, forbidden={sentinel})

    monkeypatch.setattr(final_model, "build_pipeline", guarded)
    search = final_model.fit_final_search(X, y)
    assert search.best_estimator_ is not None

    leaked_X = pd.concat([X, X.iloc[[0]].set_axis([sentinel])])
    leaked_y = pd.concat([y, y.iloc[[0]].set_axis([sentinel])])
    with pytest.raises(LeakageDetected):
        final_model.fit_final_search(leaked_X, leaked_y)
