"""Stage 6e tests: calibration, cost, tiers, intervals, conformal, subgroups."""

from __future__ import annotations

import hashlib
import math

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.metrics import roc_auc_score

from src import stage6e
from src.stage6_common import REPORTS, write_csv
from tests.conftest import LeakGuard, LeakageDetected


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(REPORTS / name)


def patient_table() -> pd.DataFrame:
    stage5 = read("stage5_oof.csv")
    patient = stage5.groupby("row_id", as_index=False).agg(
        y=("y_true", "first"),
        p=("p_calibrated", "mean"),
        sex=("sex", "first"),
        age_band=("age_band", "first"),
    )
    config = yaml.safe_load((REPORTS.parent / "configs" / "tiers.yaml").read_text(encoding="utf-8"))
    patient["tier"] = np.where(
        patient["p"] < float(config["low_cutoff"]),
        "Low",
        np.where(patient["p"] >= float(config["high_cutoff"]), "High", "Moderate"),
    )
    repeat0 = stage5[stage5["repeat"] == 0][["row_id", "uncertain"]]
    return patient.merge(repeat0, on="row_id", how="left")


def wilson(successes: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    p = successes / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return min(max(0.0, centre - half), p), max(min(1.0, centre + half), p)


def logistic_slope(z: np.ndarray, y: np.ndarray, iterations: int = 100) -> tuple[float, float]:
    design = np.column_stack([np.ones_like(z), z])
    beta = np.zeros(2)
    for _ in range(iterations):
        eta = design @ beta
        mu = 1.0 / (1.0 + np.exp(-eta))
        weight = np.clip(mu * (1.0 - mu), 1e-12, None)
        hessian = design.T @ (design * weight[:, None]) + 1e-9 * np.eye(2)
        gradient = design.T @ (y - mu)
        step = np.linalg.solve(hessian, gradient)
        beta += step
        if np.max(np.abs(step)) < 1e-11:
            break
    return float(beta[1]), float(beta[0])


def test_calibration_metrics_match_independent_recomputation():
    stage5 = read("stage5_oof.csv")
    y = stage5["y_true"].to_numpy(dtype=int)
    p = stage5["p_calibrated"].to_numpy(dtype=float)
    calibration = read("stage6e_calibration.csv")
    calibration = calibration[calibration["variant"] == stage6e.PRIMARY_MODEL].set_index("metric")

    clipped = np.clip(p, 1e-6, 1 - 1e-6)
    slope, intercept = logistic_slope(np.log(clipped / (1 - clipped)), y)
    assert abs(slope - calibration.loc["calibration_slope", "value"]) < 1e-5
    assert abs(intercept - calibration.loc["calibration_intercept", "value"]) < 1e-4

    brier = float(np.mean((p - y) ** 2))
    assert abs(brier - calibration.loc["brier", "value"]) < 1e-9

    labels = np.clip((p * 10).astype(int), 0, 9)
    ece = 0.0
    for label in np.unique(labels):
        mask = labels == label
        ece += mask.sum() / len(p) * abs(p[mask].mean() - y[mask].mean())
    assert abs(ece - calibration.loc["ece_equal_width", "value"]) < 1e-9

    boundary = float(np.mean((p <= 1e-9) | (p >= 1 - 1e-9)))
    assert abs(boundary - calibration.loc["brier", "boundary_share"]) < 1e-9
    assert boundary > 0.5


def test_cost_and_confusion_recomputed_from_patient_risks():
    patient = patient_table()
    y = patient["y"].to_numpy(dtype=int)
    p = patient["p"].to_numpy(dtype=float)
    cost = read("stage6e_cost_threshold.csv").set_index("threshold_label")

    predicted = p >= 0.5
    expected = float(np.mean(5.0 * (~predicted & (y == 1)) + (predicted & (y == 0))))
    assert abs(expected - cost.loc["default_0.5", "expected_cost_per_patient"]) < 1e-9

    optimum = float(cost.loc["cost_optimal", "threshold"])
    cost_at_optimum = float(np.mean(5.0 * ((p < optimum) & (y == 1)) + ((p >= optimum) & (y == 0))))
    assert abs(cost_at_optimum - cost.loc["cost_optimal", "expected_cost_per_patient"]) < 1e-9
    assert cost.loc["cost_optimal", "expected_cost_per_patient"] <= cost["expected_cost_per_patient"].min() + 1e-12
    assert cost.loc["cost_optimal", "expected_cost_per_patient"] < cost.loc["default_0.5", "expected_cost_per_patient"]

    tp = int(np.sum(predicted & (y == 1)))
    fn = int(np.sum(~predicted & (y == 1)))
    tn = int(np.sum(~predicted & (y == 0)))
    fp = int(np.sum(predicted & (y == 0)))
    assert (tp, fn, tn, fp) == (
        int(cost.loc["default_0.5", "tp"]),
        int(cost.loc["default_0.5", "fn"]),
        int(cost.loc["default_0.5", "tn"]),
        int(cost.loc["default_0.5", "fp"]),
    )
    stability = read("stage6e_cost_stability.csv").iloc[0]
    assert abs(float(stability["threshold_low"]) - optimum) < 1e-9
    assert float(stability["threshold_low"]) <= float(stability["threshold_high"])


def test_honest_tiers_wilson_and_npv():
    tiers = read("stage6e_honest_tiers.csv")
    rotating = tiers[tiers["source"] == "rotating_honest"].set_index("tier")
    assert int(rotating.loc[["Low", "Moderate", "High"], "n"].sum()) == 303
    assert rotating.loc["Low", "observed_rate"] < rotating.loc["Moderate", "observed_rate"]
    assert rotating.loc["Moderate", "observed_rate"] < rotating.loc["High", "observed_rate"]
    for tier in ("Low", "Moderate", "High"):
        row = rotating.loc[tier]
        low, high = wilson(int(row["n_events"]), int(row["n"]))
        assert abs(low - row["ci_low"]) < 1e-9
        assert abs(high - row["ci_high"]) < 1e-9

    low = rotating.loc["Low"]
    npv = rotating.loc["Low_NPV"]
    assert int(npv["n"]) == int(low["n"])
    assert int(npv["n_events"]) == int(low["n"]) - int(low["n_events"])
    assert abs(npv["observed_rate"] - (1.0 - low["observed_rate"])) < 1e-12
    low_npv, high_npv = wilson(int(npv["n_events"]), int(npv["n"]))
    assert abs(low_npv - npv["ci_low"]) < 1e-9
    assert abs(high_npv - npv["ci_high"]) < 1e-9

    config = yaml.safe_load((REPORTS.parent / "configs" / "tiers.yaml").read_text(encoding="utf-8"))
    in_sample = tiers[tiers["source"] == "in_sample"].set_index("tier")
    assert int(in_sample["n"].sum()) == 303
    assert int(in_sample.loc["Low", "n"]) == int(config["low_n"])
    assert abs(in_sample.loc["High", "observed_rate"] - float(config["high_rate"])) < 1e-9


def test_interval_widths_and_conformal_wilson():
    intervals = read("stage6e_intervals.csv")
    assert len(intervals) == 303
    assert intervals["row_id"].is_unique
    assert np.allclose(intervals["interval_width"], intervals["interval_high"] - intervals["interval_low"])
    assert intervals["point_in_interval"].all()
    assert ((intervals["interval_low"] >= 0) & (intervals["interval_high"] <= 1)).all()
    assert intervals["interval_low"].le(intervals["interval_high"]).all()
    summary = read("stage6e_interval_summary.csv").set_index("group")
    assert abs(float(intervals["interval_width"].mean()) - summary.loc["All", "mean_width"]) < 1e-9
    assert summary.loc["All", "ci_low"] <= summary.loc["All", "mean_width"] <= summary.loc["All", "ci_high"]

    conformal = read("stage6e_conformal_site.csv")
    assert set(conformal["stage"]) == {"before_local_calibration", "after_local_calibration"}
    assert set(conformal["feature_set"]) == {"core5", "core5_stt"}
    before = conformal[conformal["stage"] == "before_local_calibration"]
    for row in before.itertuples():
        covered = int(round(row.coverage * row.n))
        low, high = wilson(covered, int(row.n))
        assert abs(low - row.coverage_low) < 1e-6
        assert abs(high - row.coverage_high) < 1e-6
    assert not bool(conformal[conformal["site"] == "switzerland"]["reliable"].iloc[0])
    after = conformal[conformal["stage"] == "after_local_calibration"]
    before_lookup = {
        (row.feature_set, row.site): int(row.n) for row in before.itertuples()
    }
    for row in after.itertuples():
        assert 0 < int(row.n) < before_lookup[(row.feature_set, row.site)]
    assert after["coverage"].between(0.8, 1.0).all()


def test_subgroup_auc_and_reliability_flags():
    patient = patient_table()
    table = read("stage6e_subgroups.csv")
    for group in ("Female", "Male"):
        subset = patient[patient["sex"] == group]
        row = table[(table["group_type"] == "sex") & (table["group"] == group)].iloc[0]
        assert abs(roc_auc_score(subset["y"], subset["p"]) - row["roc_auc"]) < 1e-9
        assert abs(float(np.mean((subset["p"] - subset["y"]) ** 2)) - row["brier"]) < 1e-9
        assert bool(row["reliable"])
    age = table[table["group_type"] == "age_band"].set_index("group")
    assert not bool(age.loc["<50", "reliable"])
    assert not bool(age.loc[">60", "reliable"])
    assert bool(age.loc["50-60", "reliable"])
    assert int(age.loc["<50", "n_normals"]) < 30
    assert int(age.loc[">60", "n_normals"]) < 30


def test_interval_bootstrap_guard_and_negative_control(monkeypatch, zas, splits):
    X, y, _ = zas
    patient = patient_table()
    train_index, test_index = splits[0]
    real_pipeline = stage6e.build_pipeline

    def guarded(name, frame):
        return LeakGuard(real_pipeline(name, frame).steps, forbidden=test_index)

    monkeypatch.setattr(stage6e, "build_pipeline", guarded)
    monkeypatch.setattr(stage6e, "outer_splits", lambda frame, labels: [splits[0]])
    result = stage6e.build_intervals(X, y, patient, n_boot=5, min_valid=1)
    assert len(result) == len(test_index)
    assert result["interval_low"].le(result["interval_high"]).all()

    bad = [(np.arange(len(X)), np.arange(len(X)))]
    monkeypatch.setattr(stage6e, "outer_splits", lambda frame, labels: bad)
    with pytest.raises(LeakageDetected):
        stage6e.build_intervals(X, y, patient, n_boot=2, min_valid=1)


def test_interval_analysis_is_bitwise_deterministic(tmp_path):
    intervals = read("stage6e_intervals.csv")
    first = stage6e.interval_analysis(intervals)
    second = stage6e.interval_analysis(intervals)
    path_a = tmp_path / "a.csv"
    path_b = tmp_path / "b.csv"
    write_csv(first, path_a)
    write_csv(second, path_b)
    assert hashlib.sha256(path_a.read_bytes()).hexdigest() == hashlib.sha256(path_b.read_bytes()).hexdigest()
