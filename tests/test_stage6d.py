"""Stage 6d tests: model metrics, paired comparisons, guards, determinism."""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from src import stage6d
from src.stage6_common import METRICS, REPORTS, compute_metrics, nadeau_bengio, write_csv
from tests.conftest import LeakGuard, LeakageDetected


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(REPORTS / name)


def test_model_metrics_recompute_headline_scores():
    oof = read("stage6d_oof.csv")
    reported = read("stage6d_models.csv").set_index("model")
    assert len(reported) == 6
    for model in ("logreg", "svm", "stack"):
        frame = oof[oof["model"] == model]
        assert len(frame) == 1515
        assert frame["row_id"].nunique() == 303
        values = compute_metrics(frame["y_true"], frame["p"])
        row = reported.loc[model]
        for metric in METRICS:
            assert abs(values[metric] - row[metric]) < 1e-9
            assert row[f"{metric}_ci_low"] <= row[metric] <= row[f"{metric}_ci_high"]
            assert int(row[f"{metric}_valid_draws"]) == 1000
        assert int(row["n_events"]) == 1080
        assert int(row["n_normals"]) == 435
        assert bool(row["reliable"])


def test_paired_difference_and_nadeau_bengio_agree_with_saved_tables():
    oof = read("stage6d_oof.csv")
    reported = read("stage6d_paired.csv").set_index("model")
    folds = read("stage6d_fold_metrics.csv")
    baseline = oof[oof["model"] == "logreg"].sort_values(
        ["row_id", "repeat", "fold"]
    ).reset_index(drop=True)
    baseline_auc = roc_auc_score(baseline["y_true"], baseline["p"])

    n_folds = 25
    n_test = len(baseline) / n_folds
    n_train = len(baseline) - n_test
    for model in ("random_forest", "svm", "stack"):
        frame = oof[oof["model"] == model].sort_values(
            ["row_id", "repeat", "fold"]
        ).reset_index(drop=True)
        assert np.array_equal(frame["row_id"].to_numpy(), baseline["row_id"].to_numpy())
        difference = roc_auc_score(frame["y_true"], frame["p"]) - baseline_auc
        row = reported.loc[model]
        assert abs(difference - row["difference"]) < 1e-9
        assert row["ci_low"] <= row["difference"] <= row["ci_high"]
        assert row["verdict"] == "no clear difference"

        fold_diffs = []
        for split_index in range(n_folds):
            part = frame[
                (frame["repeat"] == split_index // 5) & (frame["fold"] == split_index % 5)
            ]
            base = baseline[
                (baseline["repeat"] == split_index // 5)
                & (baseline["fold"] == split_index % 5)
            ]
            fold_diffs.append(
                compute_metrics(part["y_true"], part["p"])["roc_auc"]
                - compute_metrics(base["y_true"], base["p"])["roc_auc"]
            )
        nb = nadeau_bengio(np.asarray(fold_diffs), n_test=n_test, n_train=n_train)
        assert abs(nb["mean"] - row["nb_mean"]) < 1e-9
        assert abs(nb["t"] - row["nb_t"]) < 1e-9
        assert abs(nb["p_value"] - row["nb_p"]) < 1e-9
        assert len(folds[folds["model"] == model]) == n_folds


def test_nested_oof_leak_guard_and_negative_control(monkeypatch, zas, splits):
    X, y, _ = zas
    train_index, test_index = splits[0]
    real_pipeline = stage6d.make_pipeline

    def guarded(name, frame):
        return LeakGuard(real_pipeline(name, frame).steps, forbidden=test_index)

    monkeypatch.setattr(stage6d, "make_pipeline", guarded)
    out = stage6d.nested_oof("logreg", X, y, [splits[0]])
    assert len(out) == len(test_index)
    assert out["p"].between(0, 1).all()

    with pytest.raises(LeakageDetected):
        combined_X = pd.concat([X.iloc[train_index], X.iloc[test_index]])
        combined_y = pd.concat([y.iloc[train_index], y.iloc[test_index]])
        stage6d.fit_search(combined_X, combined_y, "logreg")


def test_stack_oof_never_fits_test_rows(monkeypatch, zas, splits):
    X, y, _ = zas
    train_index, test_index = splits[0]

    class Sentinel:
        forbidden: set[int] = set()

        def __init__(self, groups):
            self.groups = groups

        def fit(self, frame, labels):
            overlap = set(frame.index) & self.forbidden
            if overlap:
                raise LeakageDetected(f"{len(overlap)} test rows entered stack fit")
            self.classes_ = np.asarray([0, 1])
            return self

        def predict_proba(self, frame):
            return np.column_stack(
                [np.full(len(frame), 0.25), np.full(len(frame), 0.75)]
            )

    Sentinel.forbidden = set(int(index) for index in test_index)
    monkeypatch.setattr(stage6d, "DomainStack", Sentinel)
    out = stage6d.stack_oof(X, y, [splits[0]], groups={})
    assert len(out) == len(test_index)
    assert set(out["row_id"]).issubset(Sentinel.forbidden)

    leaky_splits = [(np.arange(len(X)), np.arange(len(X)))]
    with pytest.raises(LeakageDetected):
        stage6d.stack_oof(X, y, leaky_splits, groups={})


def test_model_metrics_are_bitwise_deterministic(tmp_path):
    oof = read("stage6d_oof.csv")
    subset = oof[oof["model"].isin(["logreg", "svm"])].copy()
    first = stage6d.model_metrics(subset)
    second = stage6d.model_metrics(subset)
    path_a = tmp_path / "a.csv"
    path_b = tmp_path / "b.csv"
    write_csv(first, path_a)
    write_csv(second, path_b)
    assert hashlib.sha256(path_a.read_bytes()).hexdigest() == hashlib.sha256(
        path_b.read_bytes()
    ).hexdigest()
