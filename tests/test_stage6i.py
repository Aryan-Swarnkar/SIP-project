"""Stage 6i tests: H1/H2/H3 recomputation, null screen, guards, determinism."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import f as f_distribution
from scipy.stats import spearmanr

from src import stage6c, stage6i
from src.stage6_common import REPORTS
from tests.conftest import LeakGuard, LeakageDetected

MODELS = ("logreg", "random_forest")
FEATURES = stage6i.effective_feature_list()
FIGURES = REPORTS.parent / "figures"

PROPERTY_ORDER = (
    "n_encoded_columns",
    "variance_scaled",
    "prevalence_binary",
    "mean_abs_corr_other",
)


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(REPORTS / name)


def as_bool(value) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return str(value).strip().lower() in {"true", "1", "1.0"}


def test_stage6c_failure_rows_are_unchanged():
    checks = read("stage6c_checks.csv").set_index("check")
    expected = {
        "shuffle_ranking_below_real_logreg": 0.547758338,
        "shuffle_ranking_below_real_random_forest": 0.566979652,
    }
    for name, recorded in expected.items():
        row = checks.loc[name]
        assert float(row["value"]) == pytest.approx(recorded, abs=1e-9)
        assert not as_bool(row["passed"])

    shuffle = read("stage6c_shuffle.csv").set_index("model")
    assert float(shuffle.loc["logreg", "mean_spearman"]) == pytest.approx(
        0.547758338, abs=1e-9
    )
    assert float(
        shuffle.loc["random_forest", "mean_spearman"]
    ) == pytest.approx(0.566979652, abs=1e-9)


def test_h1_shuffle_distribution_recomputes_from_raw_tables(zas, splits):
    values, _ = stage6i.load_cache()
    shuffle_folds = read("stage6i_shuffle_folds.csv")
    null_folds = read("stage6i_null_folds.csv")
    replicate_table = read("stage6i_replicate_spearman.csv").set_index(
        ["model", "replicate"]
    )
    distribution = read("stage6i_shuffle_distribution.csv")

    assert len(shuffle_folds) == 2 * 10 * 25
    assert len(null_folds) == 2 * 10 * 25 * len(FEATURES)
    assert set(shuffle_folds["replicate"]) == set(range(10))

    reference = stage6i.stage6c_reference()
    for model in MODELS:
        group = shuffle_folds[shuffle_folds["model"] == model]
        assert len(group) == 250
        assert (group.groupby("replicate").size() == 25).all()
        assert (group.groupby("split_index").size() == 10).all()

        fold = distribution[
            (distribution["model"] == model)
            & (distribution["level"] == "fold")
        ].iloc[0]
        fold_values = group["spearman_vs_real"].to_numpy(dtype=float)
        assert int(fold["n"]) == 250
        assert float(fold["mean_spearman"]) == pytest.approx(
            fold_values.mean(), abs=1e-9
        )
        assert float(fold["sd_spearman"]) == pytest.approx(
            fold_values.std(ddof=1), abs=1e-6
        )
        assert float(fold["min_spearman"]) == pytest.approx(
            fold_values.min(), abs=1e-9
        )
        assert float(fold["max_spearman"]) == pytest.approx(
            fold_values.max(), abs=1e-9
        )
        assert float(fold["share_below_0.5"]) == pytest.approx(
            np.mean(fold_values < 0.5), abs=1e-9
        )
        assert float(fold["stage6c_reference_mean_spearman"]) == pytest.approx(
            reference[model], abs=1e-9
        )

        real_global = stage6i.real_importance(values, model, FEATURES).to_numpy()
        replicate_values = []
        for replicate, rep_group in null_folds[
            null_folds["model"] == model
        ].groupby("replicate"):
            wide = rep_group.pivot(
                index="split_index", columns="feature", values="null_mean_abs_shap"
            )[FEATURES]
            vector = wide.mean(axis=0).to_numpy()
            rho = spearmanr(real_global, vector).statistic
            replicate_values.append(float(rho))
            saved = replicate_table.loc[(model, int(replicate))]
            assert int(saved["n_folds"]) == 25
            assert float(saved["spearman_vs_real"]) == pytest.approx(
                rho, abs=1e-9
            )
        replicate_values = np.asarray(replicate_values, dtype=float)

        rep_row = distribution[
            (distribution["model"] == model)
            & (distribution["level"] == "replicate")
        ].iloc[0]
        assert int(rep_row["n"]) == 10
        assert float(rep_row["mean_spearman"]) == pytest.approx(
            replicate_values.mean(), abs=1e-9
        )
        assert float(rep_row["sd_spearman"]) == pytest.approx(
            replicate_values.std(ddof=1), abs=1e-6
        )
        assert float(rep_row["min_spearman"]) == pytest.approx(
            replicate_values.min(), abs=1e-9
        )
        assert float(rep_row["max_spearman"]) == pytest.approx(
            replicate_values.max(), abs=1e-9
        )
        share = float(np.mean(replicate_values < 0.5))
        assert float(rep_row["share_below_0.5"]) == pytest.approx(
            share, abs=1e-9
        )
        expected_verdict = (
            "failure is a shuffle artifact"
            if share > 0.5
            else "failure is reproducible"
        )
        assert str(rep_row["verdict"]) == expected_verdict


def test_property_baseline_is_label_free_and_recomputes(zas):
    X, _, _ = zas
    properties = stage6i.property_table(X, FEATURES)
    assert len(properties) == 54
    assert properties["kind"].value_counts().to_dict() == {
        "numeric_continuous": 23,
        "numeric_binary": 11,
        "categorical_onehot": 20,
    }
    assert int(properties["n_encoded_columns"].sum()) == 77
    assert int(properties["prevalence_binary"].notna().sum()) == 29
    assert int(properties["binary_positive_level"].notna().sum()) == 29
    numeric = properties[properties["kind"] != "categorical_onehot"]
    assert np.allclose(numeric["variance_scaled"], 1.0)
    categorical = properties[properties["kind"] == "categorical_onehot"]
    assert (
        (categorical["variance_scaled"] > 0.0)
        & (categorical["variance_scaled"] < 0.25)
    ).all()
    assert (properties["mean_abs_corr_other"] > 0.0).all()
    assert (properties["mean_abs_corr_other"] <= 1.0).all()

    baseline = read("stage6i_property_baseline.csv")
    assert len(baseline) == 2 * 54
    for model in MODELS:
        subset = baseline[baseline["model"] == model].set_index("feature")
        assert set(subset.index) == set(FEATURES)
        aligned = subset.loc[properties["feature"]]
        assert aligned["kind"].tolist() == properties["kind"].tolist()
        assert np.array_equal(
            aligned["n_encoded_columns"].to_numpy(),
            properties["n_encoded_columns"].to_numpy(),
        )
        assert np.allclose(
            aligned["variance_scaled"].to_numpy(dtype=float),
            properties["variance_scaled"].to_numpy(dtype=float),
            atol=1e-9,
        )
        assert np.allclose(
            aligned["mean_abs_corr_other"].to_numpy(dtype=float),
            properties["mean_abs_corr_other"].to_numpy(dtype=float),
            atol=1e-9,
        )
        prevalence = aligned["prevalence_binary"].to_numpy(dtype=float)
        expected = properties["prevalence_binary"].to_numpy(dtype=float)
        assert np.allclose(prevalence, expected, atol=1e-9, equal_nan=True)


def test_null_screen_recomputes_and_has_no_p_values():
    values, _ = stage6i.load_cache()
    null_folds = read("stage6i_null_folds.csv")
    null = read("stage6i_null_importance.csv")
    stage5b = read("stage5b_shap_stability.csv")

    assert len(null_folds) == 2 * 10 * 25 * len(FEATURES)
    assert len(null) == 2 * len(FEATURES)
    forbidden = [
        column
        for column in null.columns
        if any(
            token in column.lower()
            for token in ("p_value", "pvalue", "holm", "exceeds")
        )
    ]
    assert forbidden == []
    assert (null["screen_note"] == stage6i.SCREEN_NOTE).all()
    assert set(null["clears_null"].map(as_bool)) <= {True, False}

    for model in MODELS:
        real_folds = stage6i.real_fold_means(values, model, FEATURES)
        model_rows = null[null["model"] == model].set_index("feature")
        assert set(model_rows.index) == set(FEATURES)
        for feature in FEATURES:
            row = model_rows.loc[feature]
            null_values = null_folds[
                (null_folds["model"] == model)
                & (null_folds["feature"] == feature)
            ]["null_mean_abs_shap"].to_numpy(dtype=float)
            assert len(null_values) == 250
            assert int(row["n_null"]) == 250
            p95 = float(np.percentile(null_values, 95))
            real_mean = float(real_folds[feature].mean())
            assert float(row["real_mean_abs_shap"]) == pytest.approx(
                real_mean, abs=1e-9
            )
            assert float(row["null_mean_abs_shap"]) == pytest.approx(
                null_values.mean(), abs=1e-9
            )
            assert float(row["null_p95_abs_shap"]) == pytest.approx(
                p95, abs=1e-9
            )
            clears = real_mean > p95
            assert as_bool(row["clears_null"]) is clears
            expected_above = int(
                np.sum(real_folds[feature].to_numpy(dtype=float) > p95)
            )
            assert int(row["n_real_folds_above_p95"]) == expected_above
            reference = stage5b[
                (stage5b["model"] == model) & (stage5b["feature"] == feature)
            ].iloc[0]
            rank = int(reference["rank_overall"])
            assert int(row["stage5b_rank"]) == rank
            assert as_bool(row["stage5b_top10"]) is (rank <= 10)
            assert as_bool(row["top10_not_clearing"]) is (
                rank <= 10 and not clears
            )


def test_rank_regressions_recompute_and_h2_rule():
    values, _ = stage6i.load_cache()
    X, _, _ = stage6i.load_zas()
    properties = stage6i.property_table(X, FEATURES)
    design = stage6i.rank_design(properties)
    baseline = read("stage6i_property_baseline.csv")
    regression = read("stage6i_rank_regression.csv")

    for model in MODELS:
        subset = (
            baseline[baseline["model"] == model]
            .set_index("feature")
            .reindex(FEATURES)
        )
        for ranking, column in (
            ("real", "real_mean_abs_shap"),
            ("shuffled", "null_mean_abs_shap"),
        ):
            summary, _ = stage6i._fit_rank_regression(
                design, subset[column], model, ranking
            )
            row = regression[
                (regression["model"] == model)
                & (regression["ranking"] == ranking)
            ].iloc[0]
            assert int(row["n"]) == 54
            assert int(row["k_predictors"]) == summary["k_predictors"]
            assert float(row["r2"]) == pytest.approx(summary["r2"], rel=1e-9)
            assert float(row["adjusted_r2"]) == pytest.approx(
                summary["adjusted_r2"], rel=1e-9
            )
            assert float(row["f_statistic"]) == pytest.approx(
                summary["f_statistic"], rel=1e-9
            )
            assert float(row["f_p_value"]) == pytest.approx(
                summary["f_p_value"], rel=1e-7
            )

            r2 = float(row["r2"])
            n = int(row["n"])
            k = int(row["k_predictors"])
            f_stat = (r2 / k) / ((1.0 - r2) / (n - k - 1))
            p_value = float(f_distribution.sf(f_stat, k, n - k - 1))
            adjusted = 1.0 - (1.0 - r2) * (n - 1) / (n - k - 1)
            assert float(row["f_statistic"]) == pytest.approx(f_stat, rel=1e-9)
            assert float(row["f_p_value"]) == pytest.approx(p_value, rel=1e-7)
            assert float(row["adjusted_r2"]) == pytest.approx(
                adjusted, rel=1e-9
            )
            dropped = (
                ""
                if pd.isna(row["dropped_predictors"])
                else str(row["dropped_predictors"])
            )
            assert dropped == summary["dropped_predictors"]
            if ranking == "shuffled":
                assert as_bool(row["h2_rule_met"]) is (
                    adjusted >= stage6i.H2_ADJUSTED_R2
                    and p_value < stage6i.H2_F_P
                )

    verdicts = read("stage6i_hypothesis_verdicts.csv")
    h2 = verdicts[verdicts["hypothesis"] == "H2"].iloc[0]
    rules = [
        as_bool(value)
        for value in regression[regression["ranking"] == "shuffled"][
            "h2_rule_met"
        ]
    ]
    assert as_bool(h2["met"]) is all(rules)
    assert str(h2["verdict"]) == ("confirmed" if all(rules) else "refuted")


def test_property_associations_recompute():
    baseline = read("stage6i_property_baseline.csv")
    associations = read("stage6i_property_associations.csv").set_index(
        ["model", "ranking", "property"]
    )
    for model in MODELS:
        subset = baseline[baseline["model"] == model]
        for prop in PROPERTY_ORDER:
            mask = subset[prop].notna()
            for ranking, column in (
                ("real", "real_mean_abs_shap"),
                ("shuffled", "null_mean_abs_shap"),
            ):
                rho = spearmanr(
                    subset.loc[mask, prop], subset.loc[mask, column]
                ).statistic
                saved = associations.loc[(model, ranking, prop)]
                assert float(saved["spearman"]) == pytest.approx(
                    rho, abs=1e-6
                )
                assert int(saved["n_features"]) == int(mask.sum())


def test_regression_drops_constant_and_collinear_predictors():
    X, _, _ = stage6i.load_zas()
    properties = stage6i.property_table(X, FEATURES)
    design = stage6i.rank_design(properties).copy()
    design["constant_col"] = 5.0
    design["duplicate_col"] = design["mean_abs_corr_other_rank"]
    importance = pd.Series(
        np.arange(len(FEATURES), dtype=float), index=FEATURES
    )
    summary, coefficients = stage6i._fit_rank_regression(
        design, importance, "logreg", "real"
    )
    dropped = summary["dropped_predictors"]
    assert "constant_col (constant)" in dropped
    assert "duplicate_col (perfectly collinear)" in dropped
    assert "constant_col" not in summary["predictors"]
    assert "duplicate_col" not in summary["predictors"]
    assert "intercept" in summary["predictors"]
    assert set(
        coefficients[coefficients["status"] != "kept"]["status"]
    ) == {"constant", "perfectly collinear"}


def test_fit_fold_leak_guard_and_negative_control(monkeypatch, zas, splits):
    X, y, _ = zas
    _, folds = stage6i.load_cache()
    train_index, test_index = splits[0]
    fit_index = stage6c.fit_rows_for(train_index, y, 0)
    params = stage6i.fold_parameter_map(folds)[("logreg", 0)]

    original = stage6i.build_pipeline
    monkeypatch.setattr(
        stage6i,
        "build_pipeline",
        lambda name, frame: LeakGuard(
            original(name, frame).steps, forbidden=test_index
        ),
    )
    pipeline = stage6i.fit_fold(
        X.iloc[fit_index], y.iloc[fit_index], "logreg", params
    )
    assert pipeline.predict_proba(X.iloc[test_index]).shape == (
        len(test_index),
        2,
    )

    combined_X = pd.concat([X.iloc[fit_index], X.iloc[test_index]])
    combined_y = pd.concat([y.iloc[fit_index], y.iloc[test_index]])
    with pytest.raises(LeakageDetected):
        stage6i.fit_fold(combined_X, combined_y, "logreg", params)


def test_shuffled_labels_only_inside_fit_rows_and_preserve_multiset(
    monkeypatch, zas, splits
):
    X, y, _ = zas
    values, folds = stage6i.load_cache()
    train_index, test_index = splits[0]
    fit_index = stage6c.fit_rows_for(train_index, y, 0)
    params = stage6i.fold_parameter_map(folds)
    real_folds = stage6i.real_fold_means(values, "logreg", FEATURES)

    captured = {}
    original_fit = stage6i.fit_fold

    def recording_fit(X_train, y_train, model, fold_params):
        captured["index"] = X_train.index.to_numpy().copy()
        captured["y"] = y_train.to_numpy().copy()
        return original_fit(X_train, y_train, model, fold_params)

    monkeypatch.setattr(stage6i, "fit_fold", recording_fit)
    y_before = y.to_numpy().copy()
    row, fold_mean = stage6i.run_one_shuffle(
        X,
        y,
        splits,
        params,
        "logreg",
        0,
        0,
        FEATURES,
        real_folds.iloc[0].to_numpy(),
    )
    y_after = y.to_numpy().copy()

    assert np.array_equal(y_before, y_after)
    assert set(captured["index"]).isdisjoint(set(test_index))
    assert set(captured["index"]) == set(fit_index)
    assert sorted(captured["y"].tolist()) == sorted(
        y.iloc[fit_index].tolist()
    )
    assert not np.array_equal(captured["y"], y.iloc[fit_index].to_numpy())
    assert int(row["shuffle_seed"]) == stage6i.SHUFFLE_SEED_BASE
    assert len(fold_mean) == len(FEATURES)


def test_shuffle_labels_are_deterministic_and_preserve_multiset():
    labels = np.array([0, 1, 1, 0, 1, 0, 1, 1, 0, 0])
    before = labels.copy()
    first = stage6i.shuffle_labels(labels, stage6i.SHUFFLE_SEED_BASE)
    second = stage6i.shuffle_labels(labels, stage6i.SHUFFLE_SEED_BASE)
    assert np.array_equal(labels, before)
    assert np.array_equal(first, second)
    assert sorted(first.tolist()) == sorted(labels.tolist())
    rng = np.random.default_rng(stage6i.SHUFFLE_SEED_BASE)
    expected = labels.copy()
    rng.shuffle(expected)
    assert np.array_equal(first, expected)


def test_shuffle_job_and_summary_are_deterministic(zas, splits):
    X, y, _ = zas
    values, folds = stage6i.load_cache()
    params = stage6i.fold_parameter_map(folds)
    real_folds = stage6i.real_fold_means(values, "logreg", FEATURES)
    first_row, first_vector = stage6i.run_one_shuffle(
        X,
        y,
        splits,
        params,
        "logreg",
        0,
        0,
        FEATURES,
        real_folds.iloc[0].to_numpy(),
    )
    second_row, second_vector = stage6i.run_one_shuffle(
        X,
        y,
        splits,
        params,
        "logreg",
        0,
        0,
        FEATURES,
        real_folds.iloc[0].to_numpy(),
    )
    assert first_row == second_row
    assert np.allclose(first_vector, second_vector, rtol=0.0, atol=1e-12)

    first_properties = stage6i.property_table(X, FEATURES)
    second_properties = stage6i.property_table(X, FEATURES)
    assert first_properties.equals(second_properties)

    shuffle_folds = read("stage6i_shuffle_folds.csv")
    replicate_table = read("stage6i_replicate_spearman.csv")
    first_distribution = stage6i.shuffle_distribution(
        shuffle_folds, replicate_table
    )
    second_distribution = stage6i.shuffle_distribution(
        shuffle_folds, replicate_table
    )
    assert first_distribution.equals(second_distribution)
    assert stage6i.render_readme_section() == stage6i.render_readme_section()


def test_readme_stage6i_section_matches_generated_output():
    text = (
        (REPORTS.parent / "README.md")
        .read_text(encoding="utf-8")
        .replace("\r\n", "\n")
    )
    section = stage6i.render_readme_section().strip()
    assert text.count(stage6i.STAGE6I_START) == 1
    assert text.count(stage6i.STAGE6I_END) == 1
    block = f"{stage6i.STAGE6I_START}\n{section}\n{stage6i.STAGE6I_END}"
    assert block in text
    start = text.index(stage6i.STAGE6I_START)
    end = text.index(stage6i.STAGE6I_END)
    reproduc = text.index("## Reproducibility")
    assert start < end < reproduc

    assert (
        "Pre-declaration amended before results, after the Holm floor was "
        "found (min Holm p = 54/101)" in section
    )
    assert "added after seeing the shuffle failures" in section
    assert "`shuffle_ranking_below_real_logreg = 0.547758338`" in section
    assert "`shuffle_ranking_below_real_random_forest = 0.566979652`" in section
    assert "**Both remain failed.**" in section
    assert (
        "Screening, not a significance test; conservative because a 25-fold "
        "mean is compared with single-fold null values." in section
    )
    verdicts = read("stage6i_hypothesis_verdicts.csv")
    h2 = verdicts[verdicts["hypothesis"] == "H2"].iloc[0]
    h2_state = "confirmed" if as_bool(h2["met"]) else "refuted"
    assert f"H2 is **{h2_state}**" in section
    if not as_bool(h2["met"]):
        assert "unexplained" in section.lower()


def test_figure_has_no_red_pixels():
    import matplotlib.pyplot as plt

    path = FIGURES / "stage6i_null_importance.png"
    assert path.exists()
    image = plt.imread(path)
    rgb = image[..., :3] if image.ndim == 3 else np.stack([image] * 3, axis=-1)
    strongly_red = (
        (rgb[..., 0] > 0.6)
        & (rgb[..., 0] - rgb[..., 1] > 0.25)
        & (rgb[..., 0] - rgb[..., 2] > 0.25)
    )
    assert not strongly_red.any()
    assert image.shape[0] > 1000
    assert image.shape[1] > 1000


def test_run_metadata_and_output_shapes():
    metadata = read("stage6i_run_metadata.csv").set_index("key")["value"]
    replicates = int(metadata["replicates_used"])
    assert replicates in (stage6i.N_REPLICATES, stage6i.FALLBACK_REPLICATES)
    assert int(metadata["fold_shuffles_per_model"]) == 25 * replicates
    assert int(metadata["seed"]) == 42
    assert int(metadata["n_features"]) == 54
    distribution = read("stage6i_shuffle_distribution.csv")
    folds = distribution[distribution["level"] == "fold"]
    reps = distribution[distribution["level"] == "replicate"]
    assert (folds["n"] == 25 * replicates).all()
    assert (reps["n"] == replicates).all()


def test_main_calls_check_data_hashes_before_other_work(monkeypatch):
    calls = []
    monkeypatch.setattr(
        stage6i, "check_data_hashes", lambda: calls.append("hashes")
    )
    monkeypatch.setattr(stage6i, "ensure_dirs", lambda: calls.append("dirs"))
    monkeypatch.setattr(
        stage6i, "write_readme_section", lambda: calls.append("readme")
    )
    monkeypatch.setattr("sys.argv", ["stage6i", "--write-readme"])
    stage6i.main()
    assert calls == ["hashes", "dirs", "readme"]
