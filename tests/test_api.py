"""API tests: scoring parity, bounds rejection, aliases, disclaimers."""

from __future__ import annotations

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.main import DISCLAIMER, PARAMS, app, tier_for
from src.final_model import score_calibrated, score_interval, score_raw
from src.stage6_common import conformal_set

client = TestClient(app)


def sample_patient() -> dict:
    payload = json.loads(open("reports/final_model_patients.json", encoding="utf-8").read())
    record = dict(payload["patients"][0])
    record.pop("row_id", None)
    return record


def test_health_and_model_info_expose_disclaimer_and_bounds():
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["disclaimer"] == DISCLAIMER

    info = client.get("/model-info")
    assert info.status_code == 200
    body = info.json()
    assert body["n_features"] == 55
    assert len(body["bounds"]["features"]) == 55
    assert body["disclaimer"] == DISCLAIMER
    assert body["model"] == "LogReg"
    assert body["n_train"] == 303
    assert body["tiers"]["low_cutoff"] < body["tiers"]["high_cutoff"]
    assert body["conformal"]["alpha"] == 0.1
    assert any("not clinical advice" in note for note in [body["disclaimer"]])


def test_predict_matches_python_scorer_and_returns_explanations():
    patient = sample_patient()
    response = client.post("/predict", json={"features": patient})
    assert response.status_code == 200
    body = response.json()

    raw = score_raw(PARAMS, patient)
    calibrated = score_calibrated(PARAMS, patient)
    low, high = score_interval(PARAMS, patient)
    assert abs(body["raw_probability"] - raw) < 1e-12
    assert abs(body["risk"] - calibrated) < 1e-12
    assert abs(body["interval"]["low"] - low) < 1e-12
    assert abs(body["interval"]["high"] - high) < 1e-12
    assert body["tier"] == tier_for(calibrated)
    assert body["disclaimer"] == DISCLAIMER
    assert body["n_missing_features"] == 0
    assert body["missing_features"] == []

    sets, uncertain = conformal_set(np.asarray([raw]), float(PARAMS["conformal"]["q_hat"]))
    assert body["conformal_set"] == str(sets[0])
    assert body["uncertain"] == bool(uncertain[0])

    assert len(body["raising_factors"]) <= 5
    assert len(body["lowering_factors"]) <= 5
    assert all(item["contribution"] > 0 for item in body["raising_factors"])
    assert all(item["contribution"] < 0 for item in body["lowering_factors"])
    assert set(body["domain_contributions"]) == {
        "demographics",
        "symptoms_exam",
        "ecg",
        "lab_echo",
    }
    assert body["top_domain"] in body["domain_contributions"]
    categories = [item["category"] for item in body["suggestions"]]
    assert "tier" in categories and "domain" in categories


def test_missing_features_are_imputed_and_counted():
    response = client.post("/predict", json={"features": {"Age": 55, "Sex": "Female"}})
    assert response.status_code == 200
    body = response.json()
    assert body["n_missing_features"] == 53
    assert len(body["missing_features"]) == 53
    assert 0.0 <= body["risk"] <= 1.0
    assert body["disclaimer"] == DISCLAIMER


def test_sex_alias_scores_identically():
    patient = sample_patient()
    patient["Sex"] = "Fmale"
    first = client.post("/predict", json={"features": patient})
    assert first.status_code == 200
    patient["Sex"] = "Female"
    second = client.post("/predict", json={"features": patient})
    assert second.status_code == 200
    assert abs(first.json()["risk"] - second.json()["risk"]) < 1e-12
    assert abs(first.json()["raw_probability"] - second.json()["raw_probability"]) < 1e-12


@pytest.mark.parametrize(
    "features",
    [
        {"Age": 999},
        {"Age": True},
        {"Age": "55"},
        {"Sex": "Unknown"},
        {"NotAFeature": 1},
    ],
)
def test_invalid_inputs_are_rejected(features):
    response = client.post("/predict", json={"features": features})
    assert response.status_code == 422
    assert "detail" in response.json()


def test_bounds_error_points_to_model_info():
    response = client.post("/predict", json={"features": {"Age": 999}})
    assert response.status_code == 422
    assert "observed training range" in response.json()["detail"]

    response = client.post("/predict", json={"features": {"NotAFeature": 1}})
    assert response.status_code == 422
    assert "/model-info" in response.json()["detail"]
