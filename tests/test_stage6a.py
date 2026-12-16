from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.stage6_common import (
    REPORTS,
    SITE,
    logit,
    set_d_columns,
)
from tests.conftest import LeakGuard, LeakageDetected


def load_explanations() -> pd.DataFrame:
    return pd.read_csv(REPORTS / "patient_explanations.csv")


def test_every_patient_is_explained():
    frame = load_explanations()
    assert len(frame) == 303
    assert sorted(frame["row_id"].tolist()) == list(range(303))
    assert frame["row_id"].is_unique
    assert frame["risk"].between(0, 1).all()
    assert frame["tier"].isin(["Low", "Moderate", "High"]).all()


def test_risk_matches_stage5_repeat0():
    frame = load_explanations().set_index("row_id")
    stage5 = pd.read_csv(REPORTS / "stage5_oof.csv")
    repeat0 = stage5[stage5["repeat"] == 0].set_index("row_id")
    assert np.allclose(
        frame.loc[repeat0.index, "risk"].to_numpy(),
        repeat0["p_calibrated"].to_numpy(),
        atol=1e-8,
    )


def test_tier_recomputed_from_five_repeat_mean():
    frame = load_explanations().set_index("row_id")
    stage5 = pd.read_csv(REPORTS / "stage5_oof.csv")
    mean_p = stage5.groupby("row_id")["p_calibrated"].mean()
    import yaml

    tiers = yaml.safe_load((Path("configs") / "tiers.yaml").read_text(encoding="utf-8"))
    expected = np.where(
        mean_p < tiers["low_cutoff"],
        "Low",
        np.where(mean_p >= tiers["high_cutoff"], "High", "Moderate"),
    )
    assert (frame.loc[mean_p.index, "tier"].to_numpy() == expected).all()


def test_conformal_set_matches_stage5_repeat0():
    frame = load_explanations().set_index("row_id")
    stage5 = pd.read_csv(REPORTS / "stage5_oof.csv")
    repeat0 = stage5[stage5["repeat"] == 0].set_index("row_id")
    assert (
        frame.loc[repeat0.index, "conformal_set"].astype(str).to_numpy()
        == repeat0["prediction_set"].astype(str).to_numpy()
    ).all()
    assert (
        frame.loc[repeat0.index, "uncertain"].to_numpy()
        == repeat0["uncertain"].to_numpy()
    ).all()


def test_shap_values_add_to_raw_logit():
    values = pd.read_csv(REPORTS / "stage6_shap_values.csv")
    features = [column for column in set_d_columns() if column != "Exertional CP"]
    stage5 = pd.read_csv(REPORTS / "stage5_oof.csv")
    repeat0 = stage5[stage5["repeat"] == 0].set_index("row_id")
    for row_id in (0, 17, 101, 250, 302):
        row = values[
            (values["model"] == "logreg")
            & (values["repeat"] == 0)
            & (values["row_id"] == row_id)
        ].iloc[0]
        total = float(row[features].sum() + row["base_value"])
        # The cache must reproduce the deployed Stage 5a model.  Compare in
        # probability space first: the CSVs store 9 decimals, and logit() is
        # ill-conditioned for risks close to 1, so a 1e-9 risk rounding error
        # can look like a large raw-score error.
        assert abs(float(row["model_probability"]) - repeat0.loc[row_id, "p_uncalibrated"]) < 1e-6
        expected_logit = float(logit(repeat0.loc[row_id, "p_uncalibrated"]))
        assert abs(total - expected_logit) < 1e-4
        # Exact additivity is checked against the cache's own probability with
        # no cross-file rounding.
        reconstructed = 1.0 / (1.0 + np.exp(-total))
        assert abs(reconstructed - float(row["model_probability"])) < 1e-6


def test_domain_sums_equal_factor_sums():
    wide = load_explanations().set_index("row_id")
    values = pd.read_csv(REPORTS / "stage6_shap_values.csv")
    values = values[(values["model"] == "logreg") & (values["repeat"] == 0)].set_index("row_id")
    from src.stage6_common import feature_groups

    groups = feature_groups()
    for domain in ("demographics", "symptoms_exam", "ecg", "lab_echo"):
        features = [feature for feature in groups[domain] if feature in values.columns]
        assert np.allclose(
            values.loc[wide.index, features].sum(axis=1).to_numpy(),
            wide[f"shap_{domain}"].to_numpy(),
            atol=1e-8,
        )


def test_top_five_factors_have_correct_sign_and_rank():
    factors = pd.read_csv(REPORTS / "patient_explanation_factors.csv")
    assert set(factors["direction"]) == {"raising", "lowering"}
    assert (factors.groupby(["row_id", "direction"]).size() <= 5).all()
    raising = factors[factors["direction"] == "raising"]
    lowering = factors[factors["direction"] == "lowering"]
    assert (raising["shap"] > 0).all()
    assert (lowering["shap"] < 0).all()
    assert raising.groupby("row_id")["rank"].apply(list).apply(
        lambda ranks: ranks == sorted(ranks)
    ).all()


def test_sentence_is_model_wording_not_causal():
    frame = load_explanations()
    assert frame["sentence"].str.contains("not the cause of disease").all()
    assert frame["sentence"].str.contains("model").all()
    assert not frame["sentence"].str.contains("causes|because of disease", regex=True).any()


def test_site_json_matches_csv():
    payload = json.loads((SITE / "patient_explanations.json").read_text(encoding="utf-8"))
    assert payload["available"] is True
    assert payload["n_patients"] == 303
    assert len(payload["patients"]) == 303
    frame = load_explanations().set_index("row_id")
    for patient in payload["patients"][:5]:
        assert abs(patient["risk"] - frame.loc[patient["row_id"], "risk"]) < 1e-8


def test_build_patient_records_is_deterministic(tmp_path):
    from src.explain import build_patient_records

    wide_a, factors_a, patients_a = build_patient_records()
    wide_b, factors_b, patients_b = build_patient_records()
    assert wide_a.equals(wide_b)
    assert factors_a.equals(factors_b)
    assert patients_a == patients_b
    path_a = tmp_path / "a.csv"
    path_b = tmp_path / "b.csv"
    wide_a.to_csv(path_a, index=False, float_format="%.9f")
    wide_b.to_csv(path_b, index=False, float_format="%.9f")
    assert hashlib.sha256(path_a.read_bytes()).hexdigest() == hashlib.sha256(
        path_b.read_bytes()
    ).hexdigest()


def test_shap_fold_fit_guard_and_negative_control(monkeypatch, zas):
    from src import stage5b

    X, y, _ = zas
    split_index = 0
    from src.stage6_common import outer_splits

    splits = outer_splits(X, y)
    train_index, test_index = splits[split_index]
    real_build = stage5b.build_pipeline

    def guarded_build(model_name, frame):
        # Pipeline subclasses expose their steps to sklearn cloning; passing a
        # whole Pipeline as ``steps`` would hide the nested ``model__C`` params.
        return LeakGuard(real_build(model_name, frame).steps, forbidden=test_index)

    monkeypatch.setattr(stage5b, "build_pipeline", guarded_build)
    features = [column for column in set_d_columns() if column != "Exertional CP"]
    result = stage5b._fit_and_explain(
        X.iloc[train_index], y.iloc[train_index], X.iloc[test_index], "logreg", features
    )
    assert result["aggregated"].shape == (len(test_index), len(features))
    with pytest.raises(LeakageDetected):
        combined = pd.concat([X.iloc[train_index], X.iloc[test_index]])
        combined_y = pd.concat([y.iloc[train_index], y.iloc[test_index]])
        stage5b._fit_and_explain(
            combined, combined_y, X.iloc[test_index], "logreg", features
        )
