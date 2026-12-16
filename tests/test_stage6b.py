"""Stage 6b tests: decomposition, ceiling, leak distance, guards, determinism."""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from src import stage6b
from src.stage6_common import REPORTS, write_csv
from tests.conftest import LeakGuard, LeakageDetected


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(REPORTS / name)


def csv_hash(frame: pd.DataFrame, path) -> str:
    write_csv(frame, path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_decomposition_recomputes_internal_and_external_aucs():
    internal = read("stage6b_internal_oof.csv")
    external_metrics = read("stage6b_external_auc.csv")
    decomposition = read("stage6b_decomposition.csv")
    stage2 = read("stage2_results.csv")
    stage4 = read("stage4_results.csv")

    for feature_set in ("core5", "core5_stt"):
        part = internal[
            (internal["feature_set"] == feature_set) & (internal["model"] == "logreg")
        ]
        assert len(part) == 1515
        recomputed = roc_auc_score(part["y_true"], part["p"])
        row = decomposition[
            (decomposition["feature_set"] == feature_set)
            & (decomposition["model"] == "logreg")
        ].iloc[0]
        assert abs(recomputed - row["core_internal_auc"]) < 1e-9
        # The CSV stores 9 decimals, so subtracting published values cannot
        # reproduce a difference computed before rounding to better than 1e-7.
        assert abs(row["shift_loss"] - (row["core_external_auc"] - row["core_internal_auc"])) < 1e-6
        assert abs(row["feature_loss"] - (row["core_internal_auc"] - row["full_internal_auc"])) < 1e-6
        assert row["core_external_low"] <= row["core_external_auc"] <= row["core_external_high"]

    # Anchors: the full internal number is Stage 2 D_all, and the core5+STT
    # external number must reproduce Stage 4 exactly.
    full = stage2[
        (stage2["feature_set"] == "D_all")
        & (stage2["model"] == "logreg")
        & (stage2["metric"] == "roc_auc")
    ].iloc[0]
    row_stt = decomposition[
        (decomposition["feature_set"] == "core5_stt") & (decomposition["model"] == "logreg")
    ].iloc[0]
    assert abs(row_stt["full_internal_auc"] - full["value"]) < 1e-12
    stage4_row = stage4[
        (stage4["experiment"] == "A")
        & (stage4["feature_set"] == "core5_stt")
        & (stage4["model"] == "logreg")
        & (stage4["target"] == "pooled_hd")
    ].iloc[0]
    assert abs(row_stt["core_external_auc"] - stage4_row["roc_auc"]) < 1e-6


def test_external_targets_and_pooled_counts_agree():
    external = read("stage6b_external_auc.csv")
    predictions = read("stage6b_predictions.csv")
    assert set(external["experiment"]) == {"A"}
    assert set(external["feature_set"]) == {"core5", "core5_stt"}
    for (feature_set, model), group in external.groupby(["feature_set", "model"]):
        pooled = group[group["target"] == "pooled_hd"].iloc[0]
        sites = group[group["target"] != "pooled_hd"]
        assert int(sites["n"].sum()) == int(pooled["n"])
        assert int(sites["n_events"].sum()) == int(pooled["n_events"])
        rows = predictions[
            (predictions["dataset"] == "hd_external")
            & (predictions["feature_set"] == feature_set)
            & (predictions["model"] == model)
        ]
        assert len(rows) == 920
        recomputed = roc_auc_score(rows["y_true"], rows["p"])
        assert abs(recomputed - pooled["roc_auc"]) < 1e-9


def test_ceiling_flags_and_differences():
    ceiling = read("stage6b_ceiling.csv")
    assert len(ceiling) == 4
    assert np.allclose(ceiling["difference"], ceiling["site_cv_auc"] - ceiling["zas_auc"])
    swiss = ceiling[ceiling["site"] == "switzerland"].iloc[0]
    assert not bool(swiss["reliable"])
    assert int(swiss["n_normals"]) == 8
    for site in ("cleveland", "hungarian", "va"):
        row = ceiling[ceiling["site"] == site].iloc[0]
        assert bool(row["reliable"])
        assert int(row["n_normals"]) >= 30


def test_leak_distance_paired_median_and_guardrail():
    correct = read("stage6b_leak_distance_correct_rows.csv")
    leaky = read("stage6b_leak_distance_leaky_rows.csv")
    summary = read("stage6b_leak_distance.csv").set_index("pipeline")
    assert len(correct) == len(leaky) == 1515
    assert correct["row_id"].nunique() == leaky["row_id"].nunique() == 303

    patient = (
        leaky.groupby("row_id")["leaky_distance"].mean()
        - correct.groupby("row_id")["global_real_distance"].mean()
    )
    row = summary.loc["wrong_smote_first_all_minus_global_real"]
    assert abs(float(patient.median()) - row["median_distance"]) < 1e-9
    assert row["median_ci_low"] <= row["median_distance"] <= row["median_ci_high"]
    assert "fold_fit" not in summary.index  # scaler spaces are never subtracted
    assert row["median_distance"] < 0.0
    real_row = summary.loc["wrong_smote_first_real_minus_global_real"]
    assert abs(real_row["median_distance"]) < 0.05


def test_nested_shared_oof_leak_guard_and_negative_control(monkeypatch, zas, splits):
    X, y, _ = zas
    train_index, test_index = splits[0]
    real_pipeline = stage6b.shared_pipeline

    def guarded(feature_set, model_name):
        return LeakGuard(real_pipeline(feature_set, model_name).steps, forbidden=test_index)

    monkeypatch.setattr(stage6b, "shared_pipeline", guarded)
    out = stage6b.nested_shared_oof(X, y, "core5", "logreg", [splits[0]])
    assert len(out) == len(test_index)
    assert out["p"].between(0, 1).all()

    with pytest.raises(LeakageDetected):
        combined_X = pd.concat([X.iloc[train_index], X.iloc[test_index]])
        combined_y = pd.concat([y.iloc[train_index], y.iloc[test_index]])
        stage6b.fit_search(combined_X, combined_y, "core5", "logreg")


def test_decomposition_and_distance_are_bitwise_deterministic(tmp_path):
    internal = read("stage6b_internal_oof.csv")
    external = read("stage6b_external_auc.csv")
    first = stage6b.build_decomposition(internal, external)
    second = stage6b.build_decomposition(internal, external)
    assert csv_hash(first, tmp_path / "a.csv") == csv_hash(second, tmp_path / "b.csv")

    correct = read("stage6b_leak_distance_correct_rows.csv")
    leaky = read("stage6b_leak_distance_leaky_rows.csv")
    first = stage6b.summarise_distance(correct, leaky)
    second = stage6b.summarise_distance(correct, leaky)
    assert csv_hash(first, tmp_path / "c.csv") == csv_hash(second, tmp_path / "d.csv")
