"""Stage 6h tests: OOF calibration, metrics, paired Brier, spread, Q3, README, figures."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src import stage6g, stage6h
from src.stage6_common import (
    REPORTS,
    ROOT,
    calibration_slope_intercept,
    ece,
    patient_bootstrap_indices,
)

FIGURES = ROOT / "figures"
README_PATH = ROOT / "README.md"
MODELS_6G = (
    "logreg",
    "random_forest",
    "xgboost",
    "svm",
    "lightgbm",
    "stack",
    "knn",
    "gnb",
    "mlp",
    "mlp_v2",
    "elasticnet",
    "ebm",
)


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(REPORTS / name)


def as_bool(value) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return str(value).strip().lower() in {"true", "1", "1.0"}


@pytest.fixture(scope="module")
def oof6g() -> pd.DataFrame:
    return read("stage6g_oof.csv")


@pytest.fixture(scope="module")
def coof() -> pd.DataFrame:
    return read("stage6h_oof_calibrated.csv")


@pytest.fixture(scope="module")
def calibration() -> pd.DataFrame:
    return read("stage6h_calibration.csv")


@pytest.fixture(scope="module")
def paired() -> pd.DataFrame:
    return read("stage6h_paired_brier.csv")


@pytest.fixture(scope="module")
def spread() -> pd.DataFrame:
    return read("stage6h_spread.csv")


@pytest.fixture(scope="module")
def not_rescued() -> pd.DataFrame:
    return read("stage6h_not_rescued.csv")


def test_declared_constants_and_seed():
    assert stage6h.SEED == 42
    assert stage6h.CALIBRATORS == ("none", "platt", "isotonic")
    assert stage6h.CALIBRATOR_LABELS == {
        "none": "None (raw)",
        "platt": "Platt",
        "isotonic": "Isotonic",
    }
    assert stage6h.CALIBRATION_FOLDS == 5
    assert stage6h.CI_DRAWS == 1000
    assert stage6h.P_DRAWS == 10000
    assert stage6h.ECE_BINS == 10
    assert stage6h.ECE_THRESHOLD == 0.05
    assert stage6h.SATURATION_THRESHOLD == 0.20
    assert stage6h.SATURATION_LOW == 0.01
    assert stage6h.SATURATION_HIGH == 0.99
    assert stage6h.Q1_MODEL == "elasticnet"
    assert set(stage6h.Q2_FAMILY) == {
        "logreg",
        "random_forest",
        "xgboost",
        "svm",
        "lightgbm",
        "stack",
        "knn",
        "mlp_v2",
        "elasticnet",
        "ebm",
    }
    assert len(stage6h.Q2_FAMILY) == 10
    assert tuple(stage6h.Q2_EXCLUDED) == ("gnb", "mlp")
    assert set(stage6h.Q2_FAMILY) | set(stage6h.Q2_EXCLUDED) == set(
        MODELS_6G
    )
    assert set(stage6h.Q2_FAMILY) & set(stage6h.Q2_EXCLUDED) == set()
    assert stage6h.STATUS_EXPLORATORY == "secondary, exploratory"
    assert (
        stage6h.STRICT_CHECK_MESSAGE
        == "not implemented: Stage 6h is cross-fitted post-hoc calibration, "
        "not fully nested"
    )


def test_oof_output_schema_shapes_and_probability_bounds(coof, oof6g):
    assert list(coof.columns) == [
        "model",
        "calibrator",
        "row_id",
        "repeat",
        "fold",
        "cal_fold",
        "y_true",
        "p_raw",
        "p_cal",
    ]
    assert len(coof) == 12 * 3 * 1515 == 54540
    assert coof.groupby(["model", "calibrator"]).size().eq(1515).all()
    assert list(dict.fromkeys(coof["model"])) == list(
        dict.fromkeys(oof6g["model"])
    )
    assert set(coof["calibrator"]) == set(stage6h.CALIBRATORS)
    assert coof["row_id"].nunique() == 303
    assert coof["repeat"].nunique() == 5
    assert set(coof["fold"]) == set(range(5))
    assert set(coof["cal_fold"]) == set(range(5))
    assert coof["p_raw"].notna().all()
    assert coof["p_cal"].notna().all()
    assert coof["p_raw"].between(0.0, 1.0).all()
    assert coof["p_cal"].between(0.0, 1.0).all()
    assert coof["y_true"].isin([0, 1]).all()
    per_patient_truth = coof.groupby("row_id")["y_true"].nunique()
    assert int(per_patient_truth.max()) == 1
    per_patient_model_repeat = (
        coof.groupby(["model", "calibrator", "repeat"])["row_id"].nunique()
    )
    assert per_patient_model_repeat.eq(303).all()


def test_raw_none_rows_and_all_p_raw_exactly_match_stage6g(coof, oof6g):
    keys = ["model", "row_id", "repeat"]
    baseline = oof6g.copy()
    baseline["model"] = baseline["model"].astype(str)
    none_rows = coof[coof["calibrator"] == "none"].copy()
    assert len(none_rows) == len(baseline) == 18180
    assert not baseline.duplicated(keys).any()
    assert not none_rows.duplicated(keys).any()
    merged_none = baseline.merge(
        none_rows, on=keys, suffixes=("_6g", "_none"), validate="one_to_one"
    )
    assert len(merged_none) == 18180
    assert np.array_equal(
        merged_none["fold_6g"].to_numpy(dtype=int),
        merged_none["fold_none"].to_numpy(dtype=int),
    )
    assert np.array_equal(
        merged_none["y_true_6g"].to_numpy(dtype=int),
        merged_none["y_true_none"].to_numpy(dtype=int),
    )
    assert np.array_equal(
        merged_none["p_raw"].to_numpy(dtype=float),
        merged_none["p"].to_numpy(dtype=float),
    )
    assert np.array_equal(
        merged_none["p_cal"].to_numpy(dtype=float),
        merged_none["p"].to_numpy(dtype=float),
    )

    all_p = coof[keys + ["fold", "y_true", "p_raw"]].merge(
        baseline[keys + ["fold", "y_true", "p"]],
        on=keys,
        suffixes=("_6h", "_6g"),
        validate="many_to_one",
    )
    assert len(all_p) == len(coof) == 54540
    assert np.array_equal(
        all_p["fold_6h"].to_numpy(dtype=int),
        all_p["fold_6g"].to_numpy(dtype=int),
    )
    assert np.array_equal(
        all_p["y_true_6h"].to_numpy(dtype=int),
        all_p["y_true_6g"].to_numpy(dtype=int),
    )
    assert np.array_equal(
        all_p["p_raw"].to_numpy(dtype=float),
        all_p["p"].to_numpy(dtype=float),
    )


def test_cal_folds_use_seeded_stratifiedkfold_shared_by_all_models(coof):
    patient_truth = (
        coof[["row_id", "y_true"]]
        .drop_duplicates()
        .sort_values("row_id")
        .reset_index(drop=True)
    )
    ids = patient_truth["row_id"].to_numpy(dtype=int)
    y = patient_truth["y_true"].to_numpy(dtype=int)
    assert len(ids) == 303
    for repeat in range(5):
        expected = np.full(len(ids), -1, dtype=int)
        splitter = StratifiedKFold(
            n_splits=5, shuffle=True, random_state=42 + repeat
        )
        for fold, (_, test_index) in enumerate(
            splitter.split(np.zeros((len(ids), 1)), y)
        ):
            expected[test_index] = fold
        reference = (
            coof[
                (coof["repeat"] == repeat)
                & (coof["model"] == "logreg")
                & (coof["calibrator"] == "platt")
            ]
            .sort_values("row_id")
            .reset_index(drop=True)
        )
        assert np.array_equal(
            reference["row_id"].to_numpy(dtype=int), ids
        )
        assert np.array_equal(
            reference["cal_fold"].to_numpy(dtype=int), expected
        )
        counts = pd.Series(expected).value_counts().to_dict()
        assert sorted(counts.keys()) == list(range(5))
        assert all(count in (60, 61) for count in counts.values())
        subset = coof[coof["repeat"] == repeat]
        for (model, calibrator), group in subset.groupby(
            ["model", "calibrator"]
        ):
            ordered = group.sort_values("row_id")
            assert model in MODELS_6G
            assert calibrator in stage6h.CALIBRATORS
            assert np.array_equal(
                ordered["row_id"].to_numpy(dtype=int), ids
            )
            assert np.array_equal(
                ordered["cal_fold"].to_numpy(dtype=int), expected
            )


def test_cross_fit_calibrator_fits_only_on_other_patients():
    rng = np.random.default_rng(7)
    ids = np.arange(25, dtype=int)
    y = (ids % 2).astype(int)
    folds = (ids % 5).astype(int)
    p = rng.uniform(0.05, 0.95, size=len(ids))
    for calibrator in stage6h.CALIBRATORS:
        p_cal, audit = stage6h.cross_fit_calibrator(
            p, y, ids, folds, calibrator
        )
        assert p_cal.shape == p.shape
        assert np.isfinite(p_cal).all()
        assert ((p_cal >= 0.0) & (p_cal <= 1.0)).all()
        if calibrator == "none":
            assert np.array_equal(p_cal, p)
        assert len(audit) == 5
        for entry in audit:
            fit_ids = set(entry["fit_patient_ids"].tolist())
            applied_ids = set(entry["applied_patient_ids"].tolist())
            assert fit_ids.isdisjoint(applied_ids)
            assert fit_ids | applied_ids == set(ids.tolist())
            assert len(applied_ids) == 5
            assert len(fit_ids) == 20
    with pytest.raises(ValueError):
        stage6h.fit_calibrator("unknown", p, y)
    with pytest.raises(ValueError):
        stage6h.cross_fit_calibrator(p, y, ids, np.arange(25) % 4, "platt")


def test_calibrated_oof_recomputes_for_logreg_repeat_zero(coof, oof6g):
    rebuilt = stage6h.build_calibrated_oof(
        oof6g, repeats=[0], model_order=["logreg"]
    )
    order = {"none": 0, "platt": 1, "isotonic": 2}
    saved = coof[
        (coof["model"] == "logreg") & (coof["repeat"] == 0)
    ].copy()
    saved["_order"] = saved["calibrator"].map(order)
    saved = (
        saved.sort_values(["_order", "row_id"])
        .drop(columns="_order")
        .reset_index(drop=True)
    )
    rebuilt = (
        rebuilt.assign(_order=rebuilt["calibrator"].map(order))
        .sort_values(["_order", "row_id"])
        .drop(columns="_order")
        .reset_index(drop=True)
    )
    assert len(rebuilt) == len(saved) == 3 * 303
    for column in [
        "model",
        "calibrator",
        "row_id",
        "repeat",
        "fold",
        "cal_fold",
        "y_true",
    ]:
        assert rebuilt[column].tolist() == saved[column].tolist()
    assert np.allclose(
        rebuilt["p_cal"].to_numpy(dtype=float),
        saved["p_cal"].to_numpy(dtype=float),
        rtol=0.0,
        atol=1e-12,
    )
    assert np.array_equal(
        rebuilt["p_raw"].to_numpy(dtype=float),
        saved["p_raw"].to_numpy(dtype=float),
    )


def test_calibration_table_recomputes_point_metrics(
    coof, calibration
):
    required = {
        "model",
        "model_label",
        "calibrator",
        "calibrator_label",
        "n",
        "n_patients",
        "n_events",
        "n_normals",
        "prevalence",
        "brier_no_skill",
        "brier",
        "calibration_slope",
        "calibration_intercept",
        "ece_10bin",
        "saturation_rate",
        "roc_auc_before",
        "roc_auc_after",
        "n_distinct_p_raw",
        "n_distinct_p_cal",
        "auc_change_pooled",
    }
    metric_names = (
        "brier",
        "calibration_slope",
        "calibration_intercept",
        "ece_10bin",
        "saturation_rate",
        "roc_auc_before",
        "roc_auc_after",
        "n_distinct_p_cal",
    )
    for metric in metric_names:
        required.add(f"{metric}_ci_low")
        required.add(f"{metric}_ci_high")
    required.update(
        {
            "brier_valid_draws",
            "slope_valid_draws",
            "intercept_valid_draws",
            "ece_valid_draws",
            "saturation_valid_draws",
            "auc_before_valid_draws",
            "auc_after_valid_draws",
            "n_distinct_valid_draws",
        }
    )
    valid_draw_columns = [
        "brier_valid_draws",
        "slope_valid_draws",
        "intercept_valid_draws",
        "ece_valid_draws",
        "saturation_valid_draws",
        "auc_before_valid_draws",
        "auc_after_valid_draws",
        "n_distinct_valid_draws",
    ]
    assert required.issubset(calibration.columns)
    assert len(calibration) == 12 * 3 == 36
    assert (calibration["n"] == 1515).all()
    assert (calibration["n_patients"] == 303).all()
    assert (calibration["n_events"] == 1080).all()
    assert (calibration["n_normals"] == 435).all()
    assert set(calibration["model"]) == set(MODELS_6G)
    assert set(calibration["calibrator"]) == set(stage6h.CALIBRATORS)
    assert calibration["calibrator_label"].tolist() == [
        stage6h.CALIBRATOR_LABELS[value]
        for value in calibration["calibrator"]
    ]
    assert calibration["model_label"].tolist() == [
        stage6g.REPORT_LABELS[value] for value in calibration["model"]
    ]
    for column in valid_draw_columns:
        assert (calibration[column] == 1000).all()
    for _, row in calibration.iterrows():
        subset = (
            coof[
                (coof["model"] == row["model"])
                & (coof["calibrator"] == row["calibrator"])
            ]
            .sort_values(["row_id", "repeat", "fold"])
            .reset_index(drop=True)
        )
        assert len(subset) == 1515
        y = subset["y_true"].to_numpy(dtype=int)
        p_raw = subset["p_raw"].to_numpy(dtype=float)
        p_cal = subset["p_cal"].to_numpy(dtype=float)
        prevalence = float(y.mean())
        assert float(row["prevalence"]) == pytest.approx(
            prevalence, abs=1e-12
        )
        assert float(row["brier_no_skill"]) == pytest.approx(
            prevalence * (1.0 - prevalence), abs=1e-12
        )
        assert float(row["brier"]) == pytest.approx(
            float(np.mean((p_cal - y) ** 2)), abs=1e-9
        )
        slope, intercept = calibration_slope_intercept(y, p_cal)
        assert float(row["calibration_slope"]) == pytest.approx(
            slope, abs=1e-8
        )
        assert float(row["calibration_intercept"]) == pytest.approx(
            intercept, abs=1e-8
        )
        assert float(row["ece_10bin"]) == pytest.approx(
            ece(y, p_cal, bins=10, quantile=False), abs=1e-9
        )
        saturation = float(
            np.mean(
                (p_cal < stage6h.SATURATION_LOW)
                | (p_cal > stage6h.SATURATION_HIGH)
            )
        )
        assert float(row["saturation_rate"]) == pytest.approx(
            saturation, abs=1e-12
        )
        assert float(row["roc_auc_before"]) == pytest.approx(
            float(roc_auc_score(y, p_raw)), abs=1e-9
        )
        assert float(row["roc_auc_after"]) == pytest.approx(
            float(roc_auc_score(y, p_cal)), abs=1e-9
        )
        assert float(row["auc_change_pooled"]) == pytest.approx(
            float(row["roc_auc_after"]) - float(row["roc_auc_before"]),
            abs=1e-9,
        )
        assert int(row["n_distinct_p_raw"]) == int(
            np.unique(p_raw).size
        )
        assert int(row["n_distinct_p_cal"]) == int(
            np.unique(p_cal).size
        )
        for metric in metric_names:
            low = float(row[f"{metric}_ci_low"])
            high = float(row[f"{metric}_ci_high"])
            assert np.isfinite(low) and np.isfinite(high)
            assert low <= high


def test_calibration_raw_rows_match_stage6g_calibration(
    calibration, coof
):
    gf = read("stage6g_calibration.csv").set_index("model")
    raw = calibration[calibration["calibrator"] == "none"].set_index(
        "model"
    )
    assert set(raw.index) == set(gf.index)
    for column in [
        "n",
        "n_patients",
        "n_events",
        "prevalence",
        "brier_no_skill",
        "brier",
        "brier_ci_low",
        "brier_ci_high",
        "calibration_slope",
        "calibration_intercept",
        "ece_10bin",
        "ece_10bin_ci_low",
        "ece_10bin_ci_high",
        "saturation_rate",
    ]:
        left = raw[column].reindex(gf.index).to_numpy(dtype=float)
        right = gf[column].to_numpy(dtype=float)
        assert np.allclose(left, right, rtol=0.0, atol=1e-8), column


def test_calibration_brier_ci_recomputes_with_patient_bootstrap(
    coof, calibration
):
    reference = (
        coof[
            (coof["model"] == "logreg")
            & (coof["calibrator"] == "platt")
        ]
        .sort_values(["row_id", "repeat", "fold"])
        .reset_index(drop=True)
    )
    ids = reference["row_id"].to_numpy(dtype=int)
    y = reference["y_true"].to_numpy(dtype=int)
    draws = np.stack(
        patient_bootstrap_indices(ids, n_boot=1000, seed=42)
    )
    y_draws = y[draws]
    valid = y_draws.min(axis=1) != y_draws.max(axis=1)
    assert int(valid.sum()) == 1000
    for _, row in calibration.iterrows():
        subset = (
            coof[
                (coof["model"] == row["model"])
                & (coof["calibrator"] == row["calibrator"])
            ]
            .sort_values(["row_id", "repeat", "fold"])
            .reset_index(drop=True)
        )
        p = subset["p_cal"].to_numpy(dtype=float)
        values = np.mean((p[draws] - y_draws) ** 2, axis=1)[valid]
        low, high = np.percentile(values, [2.5, 97.5])
        assert float(row["brier_ci_low"]) == pytest.approx(
            float(low), abs=1e-9
        )
        assert float(row["brier_ci_high"]) == pytest.approx(
            float(high), abs=1e-9
        )
        assert int(row["brier_valid_draws"]) == int(valid.sum())


def test_fast_slope_solver_matches_stage6_common_helper(
    coof, calibration
):
    for _, row in calibration.iterrows():
        subset = coof[
            (coof["model"] == row["model"])
            & (coof["calibrator"] == row["calibrator"])
        ]
        y = subset["y_true"].to_numpy(dtype=int)
        p = subset["p_cal"].to_numpy(dtype=float)
        slope, intercept = stage6h._fast_slope_intercept(y, p)
        assert slope == pytest.approx(
            float(row["calibration_slope"]), abs=2e-3
        )
        assert intercept == pytest.approx(
            float(row["calibration_intercept"]), abs=2e-3
        )


def test_brier_only_bootstrap_engine_matches_stage6g_shared_engine(coof):
    subset = coof[
        (coof["calibrator"] == "none") & (coof["repeat"] == 0)
    ]
    model_order = list(dict.fromkeys(coof["model"]))
    baseline = (
        subset[subset["model"] == "logreg"]
        .sort_values(["row_id", "fold"])
        .reset_index(drop=True)
    )
    aligned = {}
    for model in model_order:
        frame = (
            subset[subset["model"] == model]
            .sort_values(["row_id", "fold"])
            .reset_index(drop=True)
            .copy()
        )
        assert len(frame) == len(baseline)
        for column in ("row_id", "fold", "y_true"):
            assert np.array_equal(
                frame[column].to_numpy(), baseline[column].to_numpy()
            )
        frame["p"] = frame["p_cal"].to_numpy(dtype=float)
        aligned[model] = frame
    brier_only = stage6h._brier_bootstrap_engine(
        aligned, model_order, baseline, n_draws=40, ci_draws=15
    )
    shared = stage6g.shared_bootstrap_engine(
        aligned, model_order, baseline, n_draws=40, ci_draws=15
    )
    for model in model_order:
        assert np.allclose(
            brier_only["brier"]["all"][model],
            shared["brier"]["all"][model],
            rtol=0.0,
            atol=1e-12,
        )
        assert np.allclose(
            brier_only["brier"]["ci"][model],
            shared["brier"]["ci"][model],
            rtol=0.0,
            atol=1e-12,
        )
        assert brier_only["points"][model]["brier"] == pytest.approx(
            shared["points"][model]["brier"], abs=1e-12
        )
    left = stage6g.paired_bootstrap_from_engine(
        brier_only, "brier", "elasticnet", "logreg"
    )
    right = stage6g.paired_bootstrap_from_engine(
        shared, "brier", "elasticnet", "logreg"
    )
    for key in (
        "difference",
        "ci_low",
        "ci_high",
        "bootstrap_p",
        "valid_draws",
        "p_valid_draws",
    ):
        assert left[key] == pytest.approx(right[key], abs=1e-12)


def test_paired_brier_table_recomputes_and_holm_adjusts(
    coof, calibration, paired
):
    assert len(paired) == 3 * 11 == 33
    assert set(paired["calibrator"]) == set(stage6h.CALIBRATORS)
    assert (paired["status"] == stage6h.STATUS_EXPLORATORY).all()
    expected_models = set(MODELS_6G) - {"logreg"}
    assert set(paired["model"]) == expected_models
    assert (paired["valid_draws"] == 1000).all()
    assert (paired["p_valid_draws"] == 10000).all()
    assert paired["difference"].notna().all()
    assert paired["ci_low"].notna().all()
    assert paired["ci_high"].notna().all()
    assert (paired["ci_low"] <= paired["ci_high"]).all()
    brier = (
        coof.assign(sq=(coof["p_cal"] - coof["y_true"]) ** 2)
        .groupby(["calibrator", "model"])["sq"]
        .mean()
    )
    floor = stage6g.p_floor(10000)
    for calibrator, group in paired.groupby("calibrator"):
        assert len(group) == 11
        assert set(group["model"]) == expected_models
        adjusted = stage6g.holm_adjust(
            group["bootstrap_p"].to_numpy(dtype=float)
        )
        assert np.allclose(
            group["bootstrap_p_holm"].to_numpy(dtype=float),
            adjusted,
            rtol=0.0,
            atol=1e-9,
        )
        assert (group["bootstrap_p"] >= floor - 1e-12).all()
        assert (group["bootstrap_p"] <= 1.0).all()
        assert (group["bootstrap_p_holm"] >= group["bootstrap_p"] - 1e-12).all()
        q1_rows = group[group["model"] == "elasticnet"]
        assert len(q1_rows) == 1
        assert len(group[group["question"] == "Q1"]) == 1
        for _, row in group.iterrows():
            expected_diff = float(
                brier[(calibrator, row["model"])]
                - brier[(calibrator, "logreg")]
            )
            assert float(row["difference"]) == pytest.approx(
                expected_diff, abs=1e-9
            )
            diff = float(row["difference"])
            low = float(row["ci_low"])
            high = float(row["ci_high"])
            if low <= 0.0 <= high:
                expected_verdict = "no clear difference"
            elif diff > 0:
                expected_verdict = "higher Brier than LogReg"
            else:
                expected_verdict = "lower Brier than LogReg"
            assert str(row["verdict"]) == expected_verdict
            expected_holm = stage6g._verdict_holm(
                diff,
                low,
                high,
                float(row["bootstrap_p_holm"]),
                "higher Brier than LogReg",
                "lower Brier than LogReg",
            )
            assert str(row["verdict_holm"]) == expected_holm
    expected_q = np.where(
        paired["model"] == "elasticnet", "Q1", ""
    )
    actual_q = paired["question"].fillna("").astype(str).to_numpy()
    assert np.array_equal(actual_q, expected_q)


def test_paired_brier_raw_rows_match_stage6g(paired):
    g6 = read("stage6g_paired_brier.csv").set_index("model")
    raw = (
        paired[paired["calibrator"] == "none"]
        .set_index("model")
        .reindex(g6.index)
    )
    assert set(raw.index) == set(g6.index)
    for column in [
        "difference",
        "ci_low",
        "ci_high",
        "bootstrap_p",
        "bootstrap_p_holm",
        "valid_draws",
        "p_valid_draws",
    ]:
        assert np.allclose(
            raw[column].to_numpy(dtype=float),
            g6[column].to_numpy(dtype=float),
            rtol=0.0,
            atol=1e-8,
        ), column
    for column in ["verdict", "verdict_holm"]:
        assert np.array_equal(
            raw[column].astype(str).to_numpy(),
            g6[column].astype(str).to_numpy(),
        ), column
    assert all(
        "secondary, exploratory" in str(note)
        for note in raw["note"]
    )


def test_spread_table_recomputes_for_declared_ten_model_family(
    calibration, spread
):
    assert len(spread) == 3
    assert set(spread["calibrator"]) == set(stage6h.CALIBRATORS)
    assert (spread["n_models"] == 10).all()
    assert (spread["status"] == stage6h.STATUS_EXPLORATORY).all()
    assert (spread["excluded_models"] == "gnb,mlp").all()
    assert spread["excluded_reason"].str.contains(
        "clearly worse on AUC"
    ).all()
    for _, row in spread.iterrows():
        subset = calibration[
            (calibration["calibrator"] == row["calibrator"])
            & (calibration["model"].isin(stage6h.Q2_FAMILY))
        ]
        assert len(subset) == 10
        brier = subset["brier"].to_numpy(dtype=float)
        assert float(row["min_brier"]) == pytest.approx(
            float(brier.min()), abs=1e-12
        )
        assert float(row["max_brier"]) == pytest.approx(
            float(brier.max()), abs=1e-12
        )
        assert float(row["max_minus_min"]) == pytest.approx(
            float(brier.max() - brier.min()), abs=1e-12
        )
        assert float(row["mean_brier"]) == pytest.approx(
            float(brier.mean()), abs=1e-12
        )
        assert float(row["sd_brier"]) == pytest.approx(
            float(brier.std(ddof=1)), abs=1e-12
        )
        assert float(row["max_minus_min"]) > 0.0
        assert float(row["sd_brier"]) > 0.0


def test_not_rescued_table_recomputes_predeclared_rule(
    calibration, not_rescued
):
    assert len(not_rescued) == 12 * 3 == 36
    assert set(not_rescued["calibrator"]) == set(stage6h.CALIBRATORS)
    assert set(not_rescued["model"]) == set(MODELS_6G)
    assert (not_rescued["ece_threshold"] == 0.05).all()
    assert (not_rescued["saturation_threshold"] == 0.20).all()
    assert (not_rescued["rule"] == stage6h.ECE_RULE_TEXT).all()
    merged = not_rescued.merge(
        calibration[
            [
                "model",
                "calibrator",
                "ece_10bin",
                "saturation_rate",
            ]
        ],
        on=["model", "calibrator"],
        suffixes=("", "_cal"),
        validate="one_to_one",
    )
    assert len(merged) == 36
    assert np.allclose(
        merged["ece_10bin"].to_numpy(dtype=float),
        merged["ece_10bin_cal"].to_numpy(dtype=float),
        rtol=0.0,
        atol=1e-12,
    )
    assert np.allclose(
        merged["saturation_rate"].to_numpy(dtype=float),
        merged["saturation_rate_cal"].to_numpy(dtype=float),
        rtol=0.0,
        atol=1e-12,
    )
    for _, row in not_rescued.iterrows():
        ece_flag = float(row["ece_10bin"]) > 0.05
        sat_flag = float(row["saturation_rate"]) > 0.20
        assert as_bool(row["ece_above_threshold"]) is ece_flag
        assert as_bool(row["saturation_above_threshold"]) is sat_flag
        assert as_bool(row["not_rescued"]) is (ece_flag or sat_flag)
        reasons = []
        if ece_flag:
            reasons.append("ECE > 0.05")
        if sat_flag:
            reasons.append("saturation > 0.20")
        assert str(row["reason"] if pd.notna(row["reason"]) else "") == (
            "; ".join(reasons)
        )
        assert str(row["status"]) == stage6h.STATUS_EXPLORATORY
    # The report includes every model x calibrator, including excluded
    # gnb/mlp and the raw reference; no threshold was weakened.
    assert (not_rescued["calibrator"] == "none").sum() == 12
    assert (not_rescued["model"].isin(["gnb", "mlp"])).sum() == 6


def test_predeclare_section_has_verbatim_questions_before_results():
    section = stage6h.render_predeclare_section()
    positions = [section.index(question) for question in stage6h.QUESTIONS]
    assert positions == sorted(positions)
    assert "Q1 (primary)" in stage6h.QUESTIONS[0]
    assert "Evaluate separately for Platt and isotonic" in stage6h.QUESTIONS[0]
    assert (
        "gnb and mlp v1 are excluded from this family; say so and why "
        "(they are clearly worse on AUC)." in stage6h.QUESTIONS[1]
    )
    assert (
        'Pre-declared rule: "not rescued" = after calibration ECE > 0.05 '
        "OR saturation share (share of p<0.01 or p>0.99) > 0.20."
        in stage6h.QUESTIONS[2]
    )
    assert stage6h.QUESTIONS[2].endswith(
        "not to be changed after seeing results."
    )
    assert stage6h.CAVEAT_TEXT in section
    assert "Results not yet generated" in section
    assert "secondary, exploratory" in section
    assert "Q1 answer" not in section
    assert "| Calibrator | Model |" not in section


def test_readme_stage6h_section_matches_generated_output_and_order(
    calibration, paired, spread, not_rescued
):
    text = README_PATH.read_text(encoding="utf-8").replace(
        "\r\n", "\n"
    )
    assert text.count(stage6h.STAGE6H_START) == 1
    assert text.count(stage6h.STAGE6H_END) == 1
    section = stage6h.render_readme_section().strip()
    block = (
        f"{stage6h.STAGE6H_START}\n{section}\n{stage6h.STAGE6H_END}"
    )
    assert block in text
    start = text.index(stage6h.STAGE6H_START)
    end = text.index(stage6h.STAGE6H_END)
    repro = text.index("## Reproducibility")
    assert start < end < repro
    question_positions = [
        text.index(question, start) for question in stage6h.QUESTIONS
    ]
    assert question_positions == sorted(question_positions)
    assert max(question_positions) < text.index("### Protocol", start)
    assert max(question_positions) < text.index("Q1 answer:", start)
    assert stage6h.CAVEAT_TEXT in section
    assert stage6h.STRICT_CHECK_MESSAGE in section
    assert "reserved only" in section
    assert "was not run" in section
    assert "Results not yet generated" not in section
    assert "< 0.0002 (floor 2/(n+1))" in section
    holm_floor = 11 * stage6g.p_floor(10000)
    assert holm_floor == pytest.approx(0.0022, abs=1e-4)
    assert (
        f"Holm resolution floor is 11 x 2/(10000+1) = {holm_floor:.4f}"
        in section
    )
    q1_platt = paired[
        (paired["model"] == "elasticnet")
        & (paired["calibrator"] == "platt")
    ].iloc[0]
    assert f"{q1_platt['difference']:.4f}" in section
    assert "Q1 answer:" in section
    calibrated = paired[
        (paired["model"] == "elasticnet")
        & (paired["calibrator"].isin(["platt", "isotonic"]))
    ]
    if not (calibrated["verdict_holm"] == "lower Brier than LogReg").any():
        assert "does not persist" in section
    platt_spread = spread[spread["calibrator"] == "platt"].iloc[0]
    assert f"{platt_spread['max_minus_min']:.4f}" in section
    assert "Q2 answer:" in section
    assert "Q3 answer:" in section
    assert set(not_rescued["model"]) == set(MODELS_6G)


def test_render_readme_section_reads_numbers_from_csvs(
    monkeypatch, coof, calibration, paired, spread, not_rescued
):
    calibration_copy = calibration.copy()
    target = (
        (calibration_copy["model"] == "logreg")
        & (calibration_copy["calibrator"] == "none")
    )
    calibration_copy.loc[target, "brier"] = 0.987654321
    calibration_copy.loc[target, "brier_ci_low"] = 0.9
    calibration_copy.loc[target, "brier_ci_high"] = 1.0

    paired_copy = paired.copy()
    target = (
        (paired_copy["model"] == "elasticnet")
        & (paired_copy["calibrator"] == "platt")
    )
    paired_copy.loc[target, "difference"] = -0.123456
    paired_copy.loc[target, "ci_low"] = -0.2
    paired_copy.loc[target, "ci_high"] = -0.1

    spread_copy = spread.copy()
    target = spread_copy["calibrator"] == "platt"
    spread_copy.loc[target, "max_minus_min"] = 0.071234

    not_rescued_copy = not_rescued.copy()
    target = (
        (not_rescued_copy["calibrator"] == "platt")
        & (not_rescued_copy["model"] == "elasticnet")
    )
    not_rescued_copy.loc[target, "ece_10bin"] = 0.091234

    frames = {
        "stage6h_calibration.csv": calibration_copy,
        "stage6h_paired_brier.csv": paired_copy,
        "stage6h_spread.csv": spread_copy,
        "stage6h_not_rescued.csv": not_rescued_copy,
        "stage6h_oof_calibrated.csv": coof,
    }
    monkeypatch.setattr(
        stage6h,
        "_read_report_csv",
        lambda name: frames[name].copy(),
    )
    section = stage6h.render_readme_section()
    assert "0.9877 [0.9000, 1.0000]" in section
    assert "0.1134 [0.0969, 0.1312]" not in section
    assert "-0.1235 [-0.2000, -0.1000]" in section
    assert "| Platt | 10 | 0.0946 | 0.1175 | 0.0712 |" in section
    assert "| Platt | Elastic-net LogReg | 0.091 |" in section


def test_write_readme_block_replaces_only_marked_block(
    tmp_path, monkeypatch, capsys
):
    path = tmp_path / "README.md"
    path.write_text(
        "Intro\n\n"
        f"{stage6h.STAGE6H_START}\nold stage6h\n"
        f"{stage6h.STAGE6H_END}\n\n"
        "## Reproducibility\nkeep me\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(stage6h, "README_PATH", path)
    stage6h.write_readme_block("new stage6h\n\nsecond line")
    text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    assert text.startswith("Intro\n\n")
    assert "old stage6h" not in text
    assert "new stage6h\n\nsecond line" in text
    assert text.index(stage6h.STAGE6H_START) < text.index(
        "new stage6h"
    ) < text.index(stage6h.STAGE6H_END) < text.index(
        "## Reproducibility\nkeep me"
    )
    assert text.count(stage6h.STAGE6H_START) == 1
    assert text.count(stage6h.STAGE6H_END) == 1


def test_write_readme_block_inserts_before_reproducibility(
    tmp_path, monkeypatch, capsys
):
    path = tmp_path / "README.md"
    path.write_text(
        "# Title\n\n## Reproducibility\n\nTail\n", encoding="utf-8"
    )
    monkeypatch.setattr(stage6h, "README_PATH", path)
    stage6h.write_readme_block("fresh section")
    text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    assert text.index(stage6h.STAGE6H_START) < text.index(
        "fresh section"
    ) < text.index(stage6h.STAGE6H_END) < text.index(
        "## Reproducibility"
    )
    assert text.startswith("# Title\n\n")
    assert "Tail" in text


def test_main_checks_hashes_first_for_each_mode(
    monkeypatch, capsys
):
    targets = [
        (["--predeclare"], "write_predeclare_section"),
        (["--smoke"], "run_smoke"),
        (["--write-readme"], "write_readme_section"),
        ([], "run_full_analysis"),
    ]
    for argv, target in targets:
        calls = []
        monkeypatch.setattr(
            stage6h,
            "check_data_hashes",
            lambda: calls.append("hashes"),
        )
        monkeypatch.setattr(
            stage6h,
            target,
            lambda *args, _target=target, **kwargs: calls.append(
                _target
            ),
        )
        assert stage6h.main(argv) == 0
        assert calls == ["hashes", target]


def test_strict_check_is_reserved_only(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(
        stage6h,
        "check_data_hashes",
        lambda: calls.append("hashes"),
    )
    for name in (
        "write_predeclare_section",
        "run_smoke",
        "write_readme_section",
        "run_full_analysis",
    ):
        monkeypatch.setattr(
            stage6h,
            name,
            lambda *a, _name=name, **k: calls.append(_name),
        )
    code = stage6h.main(["--strict-check"])
    assert code != 0
    assert calls == ["hashes"]
    captured = capsys.readouterr()
    assert captured.out == ""
    assert (
        captured.err.strip()
        == "not implemented: Stage 6h is cross-fitted post-hoc "
        "calibration, not fully nested"
    )
    assert captured.err.strip() == stage6h.STRICT_CHECK_MESSAGE


def test_run_smoke_writes_nothing_and_prints_projection(
    monkeypatch, capsys
):
    fake_oof = pd.DataFrame({"repeat": [0, 1, 2, 3, 4]})
    fake_calibrated = pd.DataFrame(
        {
            "model": ["logreg"],
            "calibrator": ["none"],
            "row_id": [0],
            "repeat": [0],
        }
    )
    fake_calibration = pd.DataFrame(index=range(36))
    fake_paired = pd.DataFrame(index=range(33))
    fake_spread = pd.DataFrame(index=range(3))
    fake_not_rescued = pd.DataFrame(index=range(36))
    monkeypatch.setattr(stage6h, "load_stage6g_oof", lambda: fake_oof)
    monkeypatch.setattr(
        stage6h,
        "build_calibrated_oof",
        lambda oof, repeats=None: fake_calibrated,
    )
    monkeypatch.setattr(
        stage6h,
        "build_calibration_table",
        lambda frame: fake_calibration,
    )
    monkeypatch.setattr(
        stage6h,
        "build_paired_brier",
        lambda frame: fake_paired,
    )
    monkeypatch.setattr(
        stage6h,
        "build_spread",
        lambda frame: fake_spread,
    )
    monkeypatch.setattr(
        stage6h,
        "build_not_rescued",
        lambda frame: fake_not_rescued,
    )
    for name in (
        "write_oof_calibrated",
        "write_report_csv",
        "plot_before_after",
        "plot_reliability_after",
    ):
        monkeypatch.setattr(
            stage6h,
            name,
            lambda *args, _name=name, **kwargs: (_ for _ in ()).throw(
                AssertionError(f"{_name} called by run_smoke")
            ),
        )
    projected = stage6h.run_smoke()
    assert isinstance(projected, float)
    assert projected >= 0.0
    out = capsys.readouterr().out
    assert "writes nothing" in out
    assert "[smoke] timings:" in out
    assert "projected full run" in out
    assert "no files written" in out
    assert "smoke rows calibrated=1" in out
    assert "calibration rows=36" in out
    assert "paired rows=33" in out
    assert "spread rows=3" in out
    assert "not-rescued rows=36" in out


def test_figures_have_no_red_and_use_single_blue_accent():
    import matplotlib.pyplot as plt

    accent = np.array([42, 111, 151], dtype=float) / 255.0
    assert accent[0] < accent[1] < accent[2]
    for name in (
        "stage6h_before_after.png",
        "stage6h_reliability_after.png",
    ):
        path = FIGURES / name
        assert path.exists()
        image = plt.imread(path)
        assert image.shape[0] > 1000
        assert image.shape[1] > 1000
        rgb = (
            image[..., :3]
            if image.ndim == 3
            else np.stack([image] * 3, axis=-1)
        )
        strongly_red = (
            (rgb[..., 0] > 0.6)
            & (rgb[..., 0] - rgb[..., 1] > 0.25)
            & (rgb[..., 0] - rgb[..., 2] > 0.25)
        )
        assert not strongly_red.any()
        blueish = (
            (rgb[..., 2] - rgb[..., 0] > 0.15)
            & (rgb[..., 2] - rgb[..., 1] > 0.03)
        )
        assert int(blueish.sum()) > 100
        assert float(
            np.min(np.linalg.norm(rgb - accent, axis=-1))
        ) < 1e-3
    for color in stage6h.COLORS.values():
        assert color.startswith("#") and len(color) == 7
        red, green, blue = (
            int(color[1:3], 16) / 255.0,
            int(color[3:5], 16) / 255.0,
            int(color[5:7], 16) / 255.0,
        )
        assert not (
            red > 0.6 and red - green > 0.25 and red - blue > 0.25
        )
