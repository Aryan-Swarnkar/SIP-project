"""Stage 6c tests: deletion/shuffle/agreement recomputation, guards, determinism."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from src import stage6c
from src.stage6_common import REPORTS, write_csv
from tests.conftest import LeakGuard, LeakageDetected


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(REPORTS / name)


def csv_hash(frame: pd.DataFrame, path) -> str:
    write_csv(frame, path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_deletion_summary_recomputes_from_fold_table():
    folds = read("stage6c_deletion_folds.csv")
    summary = read("stage6c_deletion.csv")
    assert len(summary) == 2 * 10 * 3
    assert set(summary["strategy"]) == {"top", "least", "random"}
    assert set(summary["k"]) == set(range(1, 11))

    for (model, k, strategy), group in summary.groupby(["model", "k", "strategy"]):
        column = {
            "top": "top_k_auc",
            "least": "least_k_auc",
            "random": "random_k_auc_mean",
        }[strategy]
        source = folds[(folds["model"] == model) & (folds["k"] == k)]
        assert len(source) == 25
        assert int(group["n_folds"].iloc[0]) == 25
        # CSVs store 9 decimals, so recomputation matches to ~1e-9 at best.
        assert abs(group["mean_auc"].iloc[0] - source[column].mean()) < 1e-6
        low, high = np.percentile(source[column], [2.5, 97.5])
        assert abs(group["ci_low"].iloc[0] - low) < 1e-6
        assert abs(group["ci_high"].iloc[0] - high) < 1e-6

    at10 = summary[summary["k"] == 10].pivot(index="model", columns="strategy", values="mean_auc")
    for model in ("logreg", "random_forest"):
        assert at10.loc[model, "top"] < at10.loc[model, "least"]
        assert at10.loc[model, "top"] < at10.loc[model, "random"]


def test_shuffle_and_agreement_summaries_recompute():
    shuffle_folds = read("stage6c_shuffle_folds.csv")
    shuffle = read("stage6c_shuffle.csv").set_index("model")
    assert len(shuffle_folds) == 2 * 25 * 5
    for model in ("logreg", "random_forest"):
        group = shuffle_folds[shuffle_folds["model"] == model]
        row = shuffle.loc[model]
        assert int(row["n_shuffles"]) == 125
        assert abs(row["mean_shuffled_auc"] - group["shuffled_auc"].mean()) < 1e-6
        low, high = np.percentile(group["shuffled_auc"], [2.5, 97.5])
        assert abs(row["auc_low"] - low) < 1e-6
        assert abs(row["auc_high"] - high) < 1e-6
        assert abs(row["mean_spearman"] - group["spearman_vs_real"].mean()) < 1e-6
        assert row["mean_top10_overlap"] == pytest.approx(group["top10_overlap"].mean(), abs=1e-6)

    agreement_folds = read("stage6c_agreement_folds.csv")
    agreement = read("stage6c_importance_agreement.csv")
    assert len(agreement_folds) == 50
    for (model, comparison), row in agreement.set_index(["model", "comparison"]).iterrows():
        column = (
            "permutation_spearman"
            if comparison == "permutation importance"
            else "coefficient_spearman"
        )
        if column not in agreement_folds:
            # RandomForest has no coefficient column.
            assert comparison == "standardized coefficients"
            assert not agreement_folds[
                agreement_folds["model"] == model
            ][column].notna().any()
            continue
        values = agreement_folds[agreement_folds["model"] == model][column].dropna()
        assert int(row["n_folds"]) == len(values)
        assert abs(row["mean_spearman"] - values.mean()) < 1e-6


def test_site_stability_table_shape_and_finite_values():
    site = read("stage6c_site_stability.csv")
    assert len(site) == 4 + 6
    assert site["comparison"].str.startswith("ZAS vs LOSO").sum() == 4
    assert site["comparison"].str.startswith("LOSO").sum() == 6
    assert site["n_features"].eq(9).all()
    finite = site[np.isfinite(site["spearman"])]
    assert len(finite) > 0
    assert finite["spearman"].between(-1, 1).all()
    assert site["top3_overlap"].between(0, 3).all()


def test_checks_record_are_booleans_and_report_failures():
    checks = read("stage6c_checks.csv")
    assert set(checks.columns) == {"check", "value", "passed", "note"}
    assert checks["check"].is_unique
    assert checks["passed"].dtype == bool
    assert len(checks) >= 10
    # A check row must carry the number it judged, even when it failed.
    assert checks["value"].notna().all()


def test_fold_fit_leak_guard_and_negative_control(monkeypatch, zas, splits):
    X, y, _ = zas
    train_index, test_index = splits[0]
    folds = read("stage6c_shap_folds.csv")
    fold = folds[(folds["model"] == "logreg") & (folds["split_index"] == 0)].iloc[0]
    params = json.loads(fold["best_params"]) if isinstance(fold["best_params"], str) else fold["best_params"]
    fit_index = stage6c.fit_rows_for(train_index, y, 0)
    assert set(fit_index).isdisjoint(set(test_index))
    assert len(fit_index) == int(round(len(train_index) * 0.75))

    original = stage6c.build_pipeline
    monkeypatch.setattr(
        stage6c,
        "build_pipeline",
        lambda name, frame: LeakGuard(original(name, frame).steps, forbidden=test_index),
    )
    pipeline = stage6c.fit_fold(X.iloc[fit_index], y.iloc[fit_index], "logreg", params)
    assert pipeline.predict_proba(X.iloc[test_index]).shape == (len(test_index), 2)

    combined_X = pd.concat([X.iloc[fit_index], X.iloc[test_index]])
    combined_y = pd.concat([y.iloc[fit_index], y.iloc[test_index]])
    with pytest.raises(LeakageDetected):
        stage6c.fit_fold(combined_X, combined_y, "logreg", params)


def test_deletion_and_shuffle_tables_are_deterministic(tmp_path):
    deletion_folds = read("stage6c_deletion_folds.csv")
    shuffle_folds = read("stage6c_shuffle_folds.csv")
    first = stage6c.summarise_deletion(deletion_folds)
    second = stage6c.summarise_deletion(deletion_folds)
    assert csv_hash(first, tmp_path / "a.csv") == csv_hash(second, tmp_path / "b.csv")

    first = stage6c.summarize_shuffle(shuffle_folds)
    second = stage6c.summarize_shuffle(shuffle_folds)
    assert csv_hash(first, tmp_path / "c.csv") == csv_hash(second, tmp_path / "d.csv")
