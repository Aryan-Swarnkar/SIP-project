"""Stage 6g tests: metrics, comparisons, calibration, importance, guards, determinism."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from src import stage6g
from src.stage6_common import (
    METRICS,
    REPORTS,
    calibration_slope_intercept,
    compute_metrics,
    ece,
    effective_features,
    feature_to_domain,
    nadeau_bengio,
    paired_bootstrap_difference,
    reliability_bins,
)
from tests.conftest import LeakGuard, LeakageDetected

NEW_MODELS = ("knn", "gnb", "mlp", "mlp_v2", "elasticnet", "ebm")
ALL_MODELS = stage6g.STAGE6D_MODEL_ORDER + stage6g.DEFAULT_MODELS


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(REPORTS / name)


def sorted_oof(oof: pd.DataFrame, model: str) -> pd.DataFrame:
    return (
        oof[oof["model"] == model]
        .sort_values(["row_id", "repeat", "fold"])
        .reset_index(drop=True)
    )


def test_model_metrics_recompute_headline_scores():
    oof = read("stage6g_oof.csv")
    reported = read("stage6g_models.csv").set_index("model")
    assert len(reported) == len(ALL_MODELS) == 12
    assert set(reported.index) == set(ALL_MODELS)
    assert len(oof) == len(ALL_MODELS) * 1515

    baseline = sorted_oof(oof, "logreg")
    assert len(baseline) == 1515
    assert baseline["row_id"].nunique() == 303
    n_events = int(baseline["y_true"].sum())
    n_normals = len(baseline) - n_events

    for model in NEW_MODELS:
        frame = sorted_oof(oof, model)
        assert len(frame) == 1515
        assert frame["row_id"].nunique() == 303
        assert frame["p"].notna().all()
        assert frame["p"].between(0.0, 1.0).all()
        for column in ("row_id", "repeat", "fold", "y_true"):
            assert np.array_equal(
                frame[column].to_numpy(), baseline[column].to_numpy()
            )
        values = compute_metrics(frame["y_true"], frame["p"])
        row = reported.loc[model]
        assert int(row["n"]) == 1515
        assert int(row["n_patients"]) == 303
        assert int(row["n_events"]) == n_events
        assert int(row["n_normals"]) == n_normals
        assert bool(row["reliable"])
        for metric in METRICS:
            assert abs(values[metric] - row[metric]) < 1e-9
            assert row[f"{metric}_ci_low"] <= row[metric] <= row[f"{metric}_ci_high"]
            assert int(row[f"{metric}_valid_draws"]) == 1000

    assert (
        reported.loc["mlp", "model_label"]
        == "MLP spec v1 (early_stopping=True fixed)"
    )
    assert (
        reported.loc["mlp_v2", "model_label"]
        == "MLP v2 (early stopping tuned in inner CV)"
    )

    protected = read("stage6g_oof_mlp.csv")
    ok, reason = stage6g.validate_checkpoint(protected, "mlp")
    assert ok, reason
    assert len(protected) == 1515

    folds = read("stage6g_fold_metrics.csv")
    assert len(folds) == len(ALL_MODELS) * stage6g.N_FOLDS
    for model in NEW_MODELS:
        frame = sorted_oof(oof, model)
        model_folds = folds[folds["model"] == model]
        assert len(model_folds) == stage6g.N_FOLDS
        for split_index in range(stage6g.N_FOLDS):
            report = model_folds[
                (model_folds["repeat"] == split_index // 5)
                & (model_folds["fold"] == split_index % 5)
            ].iloc[0]
            part = frame[
                (frame["repeat"] == split_index // 5)
                & (frame["fold"] == split_index % 5)
            ]
            values = compute_metrics(part["y_true"], part["p"])
            for metric in (
                "roc_auc", "pr_auc", "accuracy", "precision", "recall",
                "specificity", "f1", "brier",
            ):
                assert abs(values[metric] - report[metric]) < 1e-9


def test_calibration_outputs_recomputed_from_oof():
    oof = read("stage6g_oof.csv")
    metrics = read("stage6g_models.csv").set_index("model")
    calibration = read("stage6g_calibration.csv").set_index("model")
    reliability = read("stage6g_reliability.csv")
    baseline = sorted_oof(oof, "logreg")
    y_ref = baseline["y_true"].to_numpy(dtype=int)
    prevalence = float(y_ref.mean())
    brier_no_skill = float(prevalence * (1.0 - prevalence))

    assert len(calibration) == len(ALL_MODELS) == 12
    assert set(calibration.index) == set(ALL_MODELS)
    for model in ALL_MODELS:
        frame = sorted_oof(oof, model)
        y = frame["y_true"].to_numpy(dtype=int)
        p = frame["p"].to_numpy(dtype=float)
        row = calibration.loc[model]
        assert abs(float(row["prevalence"]) - prevalence) < 1e-9
        assert abs(float(row["brier_no_skill"]) - brier_no_skill) < 1e-9
        point_brier = float(np.mean((p - y) ** 2))
        assert abs(point_brier - float(row["brier"])) < 1e-9
        assert abs(point_brier - float(metrics.loc[model, "brier"])) < 1e-9
        assert float(row["brier_ci_low"]) <= point_brier <= float(row["brier_ci_high"])
        slope, intercept = calibration_slope_intercept(y, p)
        assert abs(slope - float(row["calibration_slope"])) < 1e-9
        assert abs(intercept - float(row["calibration_intercept"])) < 1e-9
        point_ece = float(ece(y, p, bins=10, quantile=False))
        assert abs(point_ece - float(row["ece_10bin"])) < 1e-9
        assert float(row["ece_10bin_ci_low"]) <= point_ece <= float(row["ece_10bin_ci_high"])
        saturation = float(np.mean((p < 0.01) | (p > 0.99)))
        assert abs(saturation - float(row["saturation_rate"])) < 1e-9

        saved_bins = reliability[reliability["model"] == model].reset_index(drop=True)
        expected_bins = reliability_bins(y, p, bins=10)
        assert len(saved_bins) == len(expected_bins)
        for column in ("bin", "n"):
            assert np.array_equal(
                saved_bins[column].to_numpy(), expected_bins[column].to_numpy()
            )
        for column in (
            "mean_predicted", "observed_rate", "observed_low", "observed_high",
        ):
            assert np.allclose(
                saved_bins[column].to_numpy(dtype=float),
                expected_bins[column].to_numpy(dtype=float),
                atol=1e-9,
                rtol=0,
            )
        assert int(saved_bins["n"].sum()) == 1515


def test_paired_difference_and_nadeau_bengio_agree_with_saved_tables():
    oof = read("stage6g_oof.csv")
    metrics = read("stage6g_models.csv").set_index("model")
    baseline = sorted_oof(oof, "logreg")
    baseline_auc = float(
        roc_auc_score(baseline["y_true"], baseline["p"])
    )
    paired_raw = read("stage6g_paired.csv")
    assert len(paired_raw) == len(ALL_MODELS) - 1 == 11
    assert set(paired_raw["model"]) == set(ALL_MODELS) - {"logreg"}
    reported = paired_raw.set_index("model")

    n_folds = stage6g.N_FOLDS
    n_test = len(baseline) / n_folds
    n_train = len(baseline) - n_test
    for model in ALL_MODELS:
        if model == "logreg":
            continue
        frame = sorted_oof(oof, model)
        for column in ("row_id", "repeat", "fold", "y_true"):
            assert np.array_equal(
                frame[column].to_numpy(), baseline[column].to_numpy()
            )
        difference = (
            float(roc_auc_score(frame["y_true"], frame["p"])) - baseline_auc
        )
        row = reported.loc[model]
        assert abs(difference - float(row["difference"])) < 1e-9
        assert float(row["ci_low"]) <= difference <= float(row["ci_high"])
        assert int(row["valid_draws"]) == 1000
        assert int(row["p_valid_draws"]) == 10000
        assert 0.0 <= float(row["bootstrap_p"]) <= 1.0
        assert float(row["bootstrap_p"]) >= stage6g.p_floor(10000) - 1e-9

        fold_diffs = []
        for split_index in range(n_folds):
            part = frame[
                (frame["repeat"] == split_index // 5)
                & (frame["fold"] == split_index % 5)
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
        assert abs(nb["mean"] - float(row["nb_mean"])) < 1e-9
        assert abs(nb["t"] - float(row["nb_t"])) < 1e-9
        assert abs(nb["p_value"] - float(row["nb_p"])) < 1e-9

        if row["ci_low"] <= 0 <= row["ci_high"]:
            assert row["verdict"] == "no clear difference"
        elif row["difference"] > 0:
            assert row["verdict"] == "higher than LogReg"
        else:
            assert row["verdict"] == "lower than LogReg"
        expected_holm_verdict = stage6g._verdict_holm(
            float(row["difference"]),
            float(row["ci_low"]),
            float(row["ci_high"]),
            float(row["bootstrap_p_holm"]),
            "higher than LogReg",
            "lower than LogReg",
        )
        assert row["verdict_holm"] == expected_holm_verdict

    expected_holm = stage6g.holm_adjust(paired_raw["bootstrap_p"].to_numpy())
    assert np.allclose(
        paired_raw["bootstrap_p_holm"].to_numpy(),
        expected_holm,
        atol=1e-8,
        rtol=0,
    )

    # Exploratory all-pairs table over the same OOF predictions.
    pairs = read("stage6g_paired_all_pairs.csv")
    n_models = len(ALL_MODELS)
    assert len(pairs) == n_models * (n_models - 1) // 2 == 66
    assert bool(pairs["exploratory"].all())
    expected_pairs = {
        (a, b)
        for index, a in enumerate(ALL_MODELS)
        for b in ALL_MODELS[index + 1 :]
    }
    assert set(zip(pairs["model_a"], pairs["model_b"])) == expected_pairs
    aucs = {model: float(metrics.loc[model, "roc_auc"]) for model in ALL_MODELS}
    for _, row in pairs.iterrows():
        assert abs(float(row["auc_a"]) - aucs[row["model_a"]]) < 1e-9
        assert abs(float(row["auc_b"]) - aucs[row["model_b"]]) < 1e-9
        assert abs(float(row["difference"]) - (aucs[row["model_a"]] - aucs[row["model_b"]])) < 2e-9
        assert float(row["ci_low"]) <= float(row["difference"]) <= float(row["ci_high"])
        assert int(row["valid_draws"]) == 1000
        assert int(row["p_valid_draws"]) == 10000
        assert float(row["bootstrap_p"]) >= stage6g.p_floor(10000) - 1e-9
        if row["ci_low"] <= 0 <= row["ci_high"]:
            assert row["verdict"] == "no clear difference"
        elif row["difference"] > 0:
            assert row["verdict"] == f"{row['model_a_label']} higher"
        else:
            assert row["verdict"] == f"{row['model_b_label']} higher"
        expected = stage6g._verdict_holm(
            float(row["difference"]),
            float(row["ci_low"]),
            float(row["ci_high"]),
            float(row["bootstrap_p_holm"]),
            f"{row['model_a_label']} higher",
            f"{row['model_b_label']} higher",
        )
        assert row["verdict_holm"] == expected
    expected_pair_holm = stage6g.holm_adjust(pairs["bootstrap_p"].to_numpy())
    assert np.allclose(
        pairs["bootstrap_p_holm"].to_numpy(),
        expected_pair_holm,
        atol=1e-8,
        rtol=0,
    )

    # Secondary paired Brier difference vs LogReg.
    brier = read("stage6g_paired_brier.csv")
    assert len(brier) == len(ALL_MODELS) - 1 == 11
    assert set(brier["model"]) == set(ALL_MODELS) - {"logreg"}
    assert (brier["status"] == "secondary, exploratory (pre-declared)").all()
    logreg_brier = float(metrics.loc["logreg", "brier"])
    for _, row in brier.iterrows():
        model_brier = float(metrics.loc[row["model"], "brier"])
        assert abs(float(row["difference"]) - (model_brier - logreg_brier)) < 2e-9
        assert float(row["ci_low"]) <= float(row["difference"]) <= float(row["ci_high"])
        assert int(row["valid_draws"]) == 1000
        assert int(row["p_valid_draws"]) == 10000
        assert float(row["bootstrap_p"]) >= stage6g.p_floor(10000) - 1e-9
        if row["ci_low"] <= 0 <= row["ci_high"]:
            assert row["verdict"] == "no clear difference"
        elif row["difference"] > 0:
            assert row["verdict"] == "higher Brier than LogReg"
        else:
            assert row["verdict"] == "lower Brier than LogReg"
        expected = stage6g._verdict_holm(
            float(row["difference"]),
            float(row["ci_low"]),
            float(row["ci_high"]),
            float(row["bootstrap_p_holm"]),
            "higher Brier than LogReg",
            "lower Brier than LogReg",
        )
        assert row["verdict_holm"] == expected
    expected_brier_holm = stage6g.holm_adjust(brier["bootstrap_p"].to_numpy())
    assert np.allclose(
        brier["bootstrap_p_holm"].to_numpy(),
        expected_brier_holm,
        atol=1e-8,
        rtol=0,
    )

    assert stage6g.p_floor(10000) == pytest.approx(2.0 / 10001.0)
    assert (
        stage6g.format_p_value(stage6g.p_floor(10000), 10000)
        == "< 0.0002 (floor 2/(n+1))"
    )


def test_shared_bootstrap_engine_matches_paired_helper():
    oof = read("stage6g_oof.csv")
    order = ["logreg", "knn"]
    baseline = sorted_oof(oof, "logreg")
    knn = sorted_oof(oof, "knn")
    engine = stage6g.shared_bootstrap_engine(
        {"logreg": baseline, "knn": knn},
        order,
        baseline,
        n_draws=40,
        ci_draws=20,
    )
    y = baseline["y_true"].to_numpy(dtype=int)
    ids = baseline["row_id"].to_numpy()
    p_knn = knn["p"].to_numpy(dtype=float)
    p_logreg = baseline["p"].to_numpy(dtype=float)
    for metric in ("roc_auc", "brier"):
        got = stage6g.paired_bootstrap_from_engine(
            engine, metric, "knn", "logreg"
        )
        ci = paired_bootstrap_difference(
            y, p_knn, p_logreg, ids, metric, n_boot=20
        )
        p = paired_bootstrap_difference(
            y, p_knn, p_logreg, ids, metric, n_boot=40
        )
        assert abs(got["difference"] - ci["difference"]) < 1e-12
        assert np.allclose(
            [got["ci_low"], got["ci_high"]],
            [ci["ci_low"], ci["ci_high"]],
            atol=1e-12,
            rtol=0,
        )
        assert got["valid_draws"] == ci["valid_draws"]
        assert abs(got["bootstrap_p"] - p["p_value"]) < 1e-12
        assert got["p_valid_draws"] == p["valid_draws"]


@pytest.mark.parametrize("name", ["knn", "elasticnet"])
def test_nested_oof_leak_guard_and_negative_control(monkeypatch, zas, splits, name):
    X, y, _ = zas
    train_index, test_index = splits[0]
    real_pipeline = stage6g.make_pipeline

    def guarded(model_name, frame):
        return LeakGuard(real_pipeline(model_name, frame).steps, forbidden=test_index)

    monkeypatch.setattr(stage6g, "make_pipeline", guarded)
    out = stage6g.nested_oof(name, X, y, [splits[0]])
    assert len(out) == len(test_index)
    assert out["p"].notna().all()
    assert out["p"].between(0, 1).all()
    assert set(out["model"]) == {name}

    with pytest.raises(LeakageDetected):
        combined_X = pd.concat([X.iloc[train_index], X.iloc[test_index]])
        combined_y = pd.concat([y.iloc[train_index], y.iloc[test_index]])
        stage6g.fit_search(combined_X, combined_y, name)


def test_nested_oof_is_bitwise_deterministic_on_one_outer_split(zas, splits):
    """Same-seed nested_oof must be bit-identical for knn and elasticnet.

    If elasticnet (saga) is ever not bit-identical on this platform, the
    fallback is np.allclose(atol=1e-12) and must be documented here; it is
    not loosened further.
    """
    X, y, _ = zas
    for name in ("knn", "elasticnet"):
        first = stage6g.nested_oof(name, X, y, [splits[0]])
        second = stage6g.nested_oof(name, X, y, [splits[0]])
        assert np.array_equal(first["p"].to_numpy(), second["p"].to_numpy()), name


def test_permutation_importance_outputs_and_quality_note():
    perm = read("stage6g_permutation_importance.csv")
    features = effective_features()
    domains = feature_to_domain()
    expected_models = list(stage6g.IMPORTANCE_MODELS)
    assert expected_models == ["elasticnet", "knn", "svm", "mlp_v2", "gnb"]
    assert len(perm) == len(expected_models) * len(features) == 270
    assert set(perm["model"]) == set(expected_models)
    assert set(perm["feature"]) == set(features)
    assert set(perm["domain"]) == {domains[feature] for feature in features}
    assert "model_quality_note" in perm.columns
    for model in expected_models:
        subset = perm[perm["model"] == model].sort_values("rank")
        assert len(subset) == len(features) == 54
        assert list(subset["rank"].astype(int)) == list(range(1, len(features) + 1))
        values = subset["importance_mean"].to_numpy(dtype=float)
        assert np.isfinite(values).all()
        assert np.all(np.diff(values) <= 1e-15)
        assert (subset["ci_low"] <= subset["ci_high"]).all()
        assert np.isfinite(subset["ci_low"]).all()
        assert np.isfinite(subset["ci_high"]).all()
        assert (subset["n_folds"] == stage6g.N_FOLDS).all()
        assert subset["top10_folds"].between(0, stage6g.N_FOLDS).all()

    gnb = perm[perm["model"] == "gnb"]
    exact_note = (
        "weak model (AUC 0.82, 71% saturated probabilities): "
        "importances explain a poor predictor"
    )
    assert stage6g.GNB_QUALITY_NOTE == exact_note
    assert (gnb["model_quality_note"] == exact_note).all()
    assert (
        perm[perm["model"] != "gnb"]["model_quality_note"].fillna("") == ""
    ).all()


def test_importance_agreement_recomputed_from_stage5b():
    perm = read("stage6g_permutation_importance.csv")
    agreement = read("stage6g_importance_agreement.csv")
    shap = read("stage5b_shap_stability.csv")
    features = effective_features()
    assert len(agreement) == len(stage6g.IMPORTANCE_MODELS) * 2 == 10
    expected_pairs = {
        (model, reference)
        for model in stage6g.IMPORTANCE_MODELS
        for reference in ("logreg", "random_forest")
    }
    assert set(zip(agreement["model"], agreement["reference_model"])) == expected_pairs
    for model in stage6g.IMPORTANCE_MODELS:
        subset = (
            perm[perm["model"] == model]
            .set_index("feature")
            .loc[features]
        )
        perm_ranks = subset["rank"].to_numpy(dtype=float)
        for reference in ("logreg", "random_forest"):
            ref_subset = (
                shap[shap["model"] == reference]
                .set_index("feature")
                .loc[features]
            )
            shap_ranks = ref_subset["rank_overall"].to_numpy(dtype=float)
            rho = float(spearmanr(perm_ranks, shap_ranks).statistic)
            row = agreement[
                (agreement["model"] == model)
                & (agreement["reference_model"] == reference)
            ].iloc[0]
            assert abs(float(row["spearman"]) - rho) < 1e-9
            assert int(row["n_features"]) == len(features) == 54
            if model == "gnb":
                assert row["model_quality_note"] == stage6g.GNB_QUALITY_NOTE
            else:
                assert pd.isna(row["model_quality_note"]) or row["model_quality_note"] == ""


def test_ebm_global_importance_is_single_fit_reference():
    ebm = read("stage6g_ebm_global_importance.csv")
    features = effective_features()
    domains = feature_to_domain()
    assert len(ebm) == len(features) == 54
    assert set(ebm["model"]) == {"ebm"}
    assert set(ebm["model_label"]) == {"EBM"}
    assert set(ebm["feature"]) == set(features)
    assert set(ebm["domain"]) == {domains[feature] for feature in features}
    assert (ebm["fit_scope"] == "single fit, not per-fold").all()
    ordered = ebm.sort_values("rank")
    assert list(ordered["rank"].astype(int)) == list(range(1, len(features) + 1))
    assert ordered["importance"].notna().all()
    assert (ordered["importance"] >= 0).all()
    assert np.all(np.diff(ordered["importance"].to_numpy(dtype=float)) <= 1e-15)
    assert (ebm["n_rows"] == 303).all()
    params = str(ebm["params"].iloc[0])
    for token in ("interactions=0", "learning_rate=0.01", "outer_bags=4", "max_rounds=300"):
        assert token in params
    assert "model_quality_note" in ebm.columns


def test_readme_stage6g_section_matches_generated_output():
    readme = (REPORTS.parent / "README.md").read_text(encoding="utf-8")
    generated = stage6g.render_readme_section()
    assert generated.strip() in readme
    for phrase in (
        "mlp_v2 was added after seeing mlp v1",
        "inner CV tuned on ROC-AUC",
        "secondary, exploratory",
        "single fit, not per-fold",
        stage6g.GNB_QUALITY_NOTE,
    ):
        assert phrase in generated
