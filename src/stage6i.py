"""Stage 6i: post-hoc null reference for the Stage 6c SHAP shuffle ranking check.

Stage 6c's two ``shuffle_ranking_below_real_*`` checks failed and stay failed.
This module is an additive, post-hoc analysis added after seeing those failures:

* H1: 10 full label-shuffle replicates per model (one shuffle seed per
  replicate, applied to the fit rows of every outer fold), 25 outer folds
  each, using the exact Stage 6c fit-subset and SHAP aggregation protocol.
* H2: a label-free per-feature property baseline for the shuffled ranking.
* H3: the same regression on the real ranking, descriptive only.
* Part B: a descriptive null-importance screen.  It is not a significance
  test and deliberately has no p-values or multiplicity adjustment.

Nothing in Stage 6c is modified.  ``check_data_hashes()`` is the first
substantive call in ``main()`` and ``smoke()``.
"""

from __future__ import annotations

import argparse
import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import numpy as np
import pandas as pd
from scipy.stats import f as f_distribution
from scipy.stats import spearmanr

from src.cv import SEED, build_pipeline
from src.stage5b import _encoded_feature_mapping
from src.stage6_common import (
    FIGURES,
    REPORTS,
    check_data_hashes,
    compute_metrics,
    effective_features,
    ensure_dirs,
    feature_to_domain,
    load_zas,
    outer_splits,
    print_summary,
    print_table,
    write_csv,
)
from src import stage6c

CACHE_PATH = REPORTS / "stage6_shap_values.csv"
FOLDS_PATH = REPORTS / "stage6_shap_folds.csv"
STAGE5B_PATH = REPORTS / "stage5b_shap_stability.csv"
STAGE6C_CHECKS_PATH = REPORTS / "stage6c_checks.csv"
README_PATH = REPORTS.parent / "README.md"

STAGE6I_START = "<!-- STAGE6I_START -->"
STAGE6I_END = "<!-- STAGE6I_END -->"

MODELS = ("logreg", "random_forest")
MODEL_LABELS = {"logreg": "LogReg", "random_forest": "RandomForest"}

N_REPLICATES = 10
FALLBACK_REPLICATES = 4
SMOKE_JOBS = 5
RUNTIME_LIMIT_SECONDS = 30 * 60

# Pre-declared H2 decision rule, amended before any Stage 6i result existed.
H2_ADJUSTED_R2 = 0.10
H2_F_P = 0.05
NULL_PERCENTILE = 95.0

SHUFFLE_SEED_BASE = SEED + 6000
SHUFFLE_LEVEL = 0.5
SCREEN_NOTE = (
    "screening, not a significance test; conservative because a 25-fold mean "
    "is compared with single-fold null values"
)

COLORS = {
    "ink": "#1F2933",
    "muted": "#7B8794",
    "accent": "#2A6F97",
    "band": "#A8C6DA",
    "grid": "#D9DEE3",
    "paper": "#FFFFFF",
}


def load_cache() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the Stage 6c real SHAP cache exactly as Stage 6c does."""
    return stage6c.load_cache()


def effective_feature_list() -> list[str]:
    features = effective_features()
    if len(features) != 54:
        raise RuntimeError(f"expected 54 effective features, got {len(features)}")
    return features


def feature_kind(series: pd.Series) -> str:
    """Label-free type of an original feature."""
    if pd.api.types.is_numeric_dtype(series):
        return "numeric_binary" if series.nunique(dropna=True) <= 2 else "numeric_continuous"
    return "categorical_onehot"


def _fixed_frame(X: pd.DataFrame) -> pd.DataFrame:
    """Apply the pipeline's Sex typo fix for label-free property calculations."""
    frame = X.copy()
    if "Sex" in frame.columns:
        frame["Sex"] = frame["Sex"].replace({"Fmale": "Female"})
    return frame


def encoded_matrix(
    X: pd.DataFrame, features: list[str]
) -> tuple[np.ndarray, list[str], list[str]]:
    """Label-free encoded matrix: numeric as-is, categoricals one-hot (no drop).

    This mirrors the pipeline's one-hot convention (all levels, no reference
    level dropped) so the encoded-column counts match the SHAP mapping.
    """
    columns: list[np.ndarray] = []
    names: list[str] = []
    owners: list[str] = []
    for feature in features:
        series = X[feature]
        if pd.api.types.is_numeric_dtype(series):
            columns.append(series.to_numpy(dtype=float))
            names.append(feature)
            owners.append(feature)
        else:
            levels = sorted(series.dropna().astype(str).unique())
            for level in levels:
                columns.append((series.astype(str) == level).to_numpy(dtype=float))
                names.append(f"{feature}={level}")
                owners.append(feature)
    matrix = np.column_stack(columns)
    return matrix, names, owners


def mean_abs_correlation_other(
    matrix: np.ndarray, owners: list[str], features: list[str]
) -> dict[str, float]:
    """Mean absolute Pearson correlation with columns of other features."""
    result: dict[str, float] = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        correlation = np.corrcoef(matrix, rowvar=False)
    for feature in features:
        own = [index for index, owner in enumerate(owners) if owner == feature]
        other = [index for index, owner in enumerate(owners) if owner != feature]
        block = correlation[np.ix_(own, other)]
        finite = block[np.isfinite(block)]
        result[feature] = float(np.mean(np.abs(finite))) if finite.size else float("nan")
    return result


def scaled_variance(series: pd.Series) -> float:
    """Variance of the label-free scaled column.

    Numeric columns are standardized on all rows, so their variance is 1 by
    construction.  Categorical features contribute one-hot columns; we report
    the mean of p(1-p) over their levels.  This definition is fixed before
    looking at any Stage 6i ranking.
    """
    if pd.api.types.is_numeric_dtype(series):
        values = series.to_numpy(dtype=float)
        return 1.0 if np.std(values, ddof=0) > 0 else 0.0
    probabilities = series.value_counts(normalize=True, dropna=True).to_numpy(dtype=float)
    return float(np.mean(probabilities * (1.0 - probabilities)))


def binary_prevalence(series: pd.Series) -> tuple[float, str]:
    """Prevalence of the positive level for two-level features.

    Numeric: the level 1.  Strings: the level that is not the alphabetically
    first level, so Y/N features use Y and Sex uses Female after the typo fix.
    """
    levels = sorted(series.dropna().astype(str).unique())
    if len(levels) != 2:
        return float("nan"), ""
    if pd.api.types.is_numeric_dtype(series):
        positive = sorted(series.dropna().unique())[-1]
        return float((series == positive).mean()), str(positive)
    positive = levels[1]
    return float((series.astype(str) == positive).mean()), positive


def property_table(X: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Label-free properties for every original feature (no labels used)."""
    fixed = _fixed_frame(X)
    matrix, names, owners = encoded_matrix(fixed, features)
    corr = mean_abs_correlation_other(matrix, owners, features)
    domains = feature_to_domain()
    rows = []
    for feature in features:
        series = fixed[feature]
        kind = feature_kind(series)
        prevalence, positive = binary_prevalence(series)
        rows.append(
            {
                "feature": feature,
                "domain": domains.get(feature, ""),
                "kind": kind,
                "n_encoded_columns": int(series.nunique(dropna=True))
                if kind == "categorical_onehot"
                else 1,
                "variance_scaled": scaled_variance(series),
                "prevalence_binary": prevalence,
                "binary_positive_level": positive if positive else np.nan,
                "mean_abs_corr_other": corr[feature],
            }
        )
    table = pd.DataFrame(rows)
    if int(table["n_encoded_columns"].sum()) != len(names):
        raise RuntimeError("encoded-column counts do not match the label-free matrix")
    if len(names) != 77:
        raise RuntimeError(f"expected 77 encoded columns, got {len(names)}")
    return table


def real_fold_means(
    values: pd.DataFrame, model: str, features: list[str]
) -> pd.DataFrame:
    """Per-fold mean absolute SHAP on the fold's test rows (25 x 54)."""
    cache = values[values["model"] == model]
    rows = []
    for split_index in range(25):
        repeat, fold = split_index // 5, split_index % 5
        part = cache[
            (cache["repeat"] == repeat) & (cache["fold"] == fold)
        ].sort_values("row_id")
        if part.empty:
            raise RuntimeError(f"missing cache rows for {model} split {split_index}")
        rows.append(part[features].abs().mean(axis=0).to_numpy(dtype=float))
    return pd.DataFrame(rows, columns=features)


def real_importance(values: pd.DataFrame, model: str, features: list[str]) -> pd.Series:
    fold_means = real_fold_means(values, model, features)
    return pd.Series(fold_means.mean(axis=0).to_numpy(), index=features)


def shuffle_labels(y_fit: np.ndarray, seed: int) -> np.ndarray:
    """Permute only the fit-row labels; the caller never passes test labels."""
    rng = np.random.default_rng(seed)
    shuffled = np.asarray(y_fit).copy()
    rng.shuffle(shuffled)
    return shuffled


def fit_fold(
    X_train: pd.DataFrame, y_train: pd.Series, model_name: str, params: dict
):
    """Identical to Stage 6c.fit_fold, kept local so tests can guard fit rows."""
    pipeline = build_pipeline(model_name, X_train)
    if params:
        pipeline.set_params(**params)
    pipeline.fit(X_train, y_train)
    return pipeline


def fold_parameter_map(folds: pd.DataFrame) -> dict[tuple[str, int], dict]:
    params: dict[tuple[str, int], dict] = {}
    for model in MODELS:
        subset = folds[folds["model"] == model]
        for _, row in subset.iterrows():
            params[(model, int(row["split_index"]))] = row["best_params"]
    return params


def run_one_shuffle(
    X: pd.DataFrame,
    y: pd.Series,
    splits,
    params: dict[tuple[str, int], dict],
    model: str,
    split_index: int,
    replicate: int,
    features: list[str],
    real_fold_row: np.ndarray,
) -> tuple[dict, np.ndarray]:
    """Fit one shuffled-label model and return its fold-level statistics."""
    train_index, test_index = splits[split_index]
    fit_index = stage6c.fit_rows_for(train_index, y, split_index)
    X_fit = X.iloc[fit_index]
    X_test = X.iloc[test_index]
    y_test = y.iloc[test_index].to_numpy()
    seed = SHUFFLE_SEED_BASE + replicate
    shuffled = shuffle_labels(y.iloc[fit_index].to_numpy(), seed)
    pipeline = fit_fold(
        X_fit,
        pd.Series(shuffled, index=X_fit.index),
        model,
        params[(model, split_index)],
    )
    probability = pipeline.predict_proba(X_test)[:, 1]
    auc = (
        compute_metrics(y_test, probability)["roc_auc"]
        if len(np.unique(y_test)) == 2
        else float("nan")
    )
    aggregated, _ = stage6c.shap_values_for_fitted(
        pipeline, X_fit, X_test, features, model
    )
    fold_mean = np.abs(aggregated).mean(axis=0)
    rho = spearmanr(real_fold_row, fold_mean).statistic
    real_top10 = set(
        np.asarray(features)[np.argsort(-real_fold_row)[:10]].tolist()
    )
    shuffled_top10 = set(
        np.asarray(features)[np.argsort(-fold_mean)[:10]].tolist()
    )
    row = {
        "model": model,
        "model_label": MODEL_LABELS[model],
        "replicate": replicate,
        "split_index": split_index,
        "repeat": split_index // 5,
        "fold": split_index % 5,
        "shuffle_seed": seed,
        "shuffled_auc": float(auc),
        "spearman_vs_real": float(rho) if np.isfinite(rho) else float("nan"),
        "top10_overlap": len(real_top10 & shuffled_top10),
    }
    return row, fold_mean


def _checkpoint_frames(
    shuffle_rows: list[dict], null_rows: list[dict]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    shuffle = pd.DataFrame(shuffle_rows)
    null = pd.DataFrame(null_rows)
    return shuffle, null


def run_shuffle_analysis(
    X: pd.DataFrame,
    y: pd.Series,
    values: pd.DataFrame,
    folds: pd.DataFrame,
    features: list[str],
    replicates: int,
    reuse: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run every replicate/fold job, checkpointing the two raw audit tables."""
    splits = outer_splits(X, y)
    params = fold_parameter_map(folds)
    real_folds = {
        model: real_fold_means(values, model, features) for model in MODELS
    }
    real_global = {
        model: real_folds[model].mean(axis=0).to_numpy() for model in MODELS
    }

    shuffle_path = REPORTS / "stage6i_shuffle_folds.csv"
    null_path = REPORTS / "stage6i_null_folds.csv"
    shuffle_rows: list[dict] = []
    null_rows: list[dict] = []
    completed: set[tuple[str, int]] = set()

    if reuse and shuffle_path.exists() and null_path.exists():
        old_shuffle = pd.read_csv(shuffle_path)
        old_null = pd.read_csv(null_path)
        for model in MODELS:
            for replicate in range(replicates):
                sh = old_shuffle[
                    (old_shuffle["model"] == model)
                    & (old_shuffle["replicate"] == replicate)
                ]
                nu = old_null[
                    (old_null["model"] == model)
                    & (old_null["replicate"] == replicate)
                ]
                if len(sh) == 25 and len(nu) == 25 * len(features):
                    completed.add((model, replicate))
        keep = {
            (row["model"], int(row["replicate"])) for row in old_shuffle.to_dict("records")
        } & completed
        shuffle_rows = [
            row
            for row in old_shuffle.to_dict("records")
            if (row["model"], int(row["replicate"])) in keep
        ]
        null_rows = [
            row
            for row in old_null.to_dict("records")
            if (row["model"], int(row["replicate"])) in keep
        ]
        print(
            f"[reuse] {len(completed)} complete replicate(s) per model found",
            flush=True,
        )

    total_jobs = len(MODELS) * replicates * 25
    done_jobs = len(completed) * 25
    overall_started = time.perf_counter()

    for model in MODELS:
        model_started = time.perf_counter()
        model_jobs = 0
        for replicate in range(replicates):
            if (model, replicate) in completed:
                continue
            replicate_started = time.perf_counter()
            fold_vectors: list[np.ndarray] = []
            for split_index in range(25):
                row, fold_mean = run_one_shuffle(
                    X,
                    y,
                    splits,
                    params,
                    model,
                    split_index,
                    replicate,
                    features,
                    real_folds[model].iloc[split_index].to_numpy(),
                )
                shuffle_rows.append(row)
                fold_vectors.append(fold_mean)
                null_rows.extend(
                    {
                        "model": model,
                        "model_label": MODEL_LABELS[model],
                        "replicate": replicate,
                        "split_index": split_index,
                        "repeat": split_index // 5,
                        "fold": split_index % 5,
                        "shuffle_seed": row["shuffle_seed"],
                        "feature": feature,
                        "null_mean_abs_shap": float(value),
                    }
                    for feature, value in zip(features, fold_mean)
                )
                model_jobs += 1
                done_jobs += 1
                if (split_index + 1) % 5 == 0:
                    print(
                        f"[shuffle] {MODEL_LABELS[model]} replicate "
                        f"{replicate + 1}/{replicates}, fold {split_index + 1}/25 "
                        f"({time.perf_counter() - replicate_started:.1f}s this replicate)",
                        flush=True,
                    )
            replicate_vector = np.mean(np.asarray(fold_vectors), axis=0)
            rho = spearmanr(real_global[model], replicate_vector).statistic
            print(
                f"[replicate] {MODEL_LABELS[model]} replicate {replicate + 1}: "
                f"global Spearman vs real = {rho:.6f}",
                flush=True,
            )
            shuffle_frame, null_frame = _checkpoint_frames(shuffle_rows, null_rows)
            write_csv(shuffle_frame, shuffle_path)
            write_csv(null_frame, null_path)
        model_elapsed = time.perf_counter() - model_started
        if model_jobs:
            print(
                f"[shuffle] {MODEL_LABELS[model]} done: {model_jobs} jobs in "
                f"{model_elapsed / 60:.2f} min "
                f"({model_elapsed / model_jobs:.2f}s/job); "
                f"overall {done_jobs}/{total_jobs} jobs",
                flush=True,
            )

    shuffle = pd.DataFrame(shuffle_rows).sort_values(
        ["model", "replicate", "split_index"], ignore_index=True
    )
    null = pd.DataFrame(null_rows).sort_values(
        ["model", "replicate", "split_index", "feature"], ignore_index=True
    )
    write_csv(shuffle, shuffle_path)
    write_csv(null, null_path)
    print(
        f"[shuffle] total {time.perf_counter() - overall_started:.1f}s; "
        f"raw tables written",
        flush=True,
    )
    return shuffle, null


def replicate_table(
    shuffle_folds: pd.DataFrame,
    null_folds: pd.DataFrame,
    values: pd.DataFrame,
    features: list[str],
) -> pd.DataFrame:
    """Aggregate each replicate's 25 fold vectors into one global ranking."""
    rows = []
    for model in MODELS:
        real_global = real_importance(values, model, features).to_numpy()
        real_top10 = set(
            np.asarray(features)[np.argsort(-real_global)[:10]].tolist()
        )
        subset = null_folds[null_folds["model"] == model]
        for replicate, group in subset.groupby("replicate"):
            wide = group.pivot(
                index="split_index", columns="feature", values="null_mean_abs_shap"
            )[features]
            vector = wide.mean(axis=0).to_numpy()
            rho = spearmanr(real_global, vector).statistic
            top10 = set(np.asarray(features)[np.argsort(-vector)[:10]].tolist())
            rows.append(
                {
                    "model": model,
                    "model_label": MODEL_LABELS[model],
                    "replicate": int(replicate),
                    "shuffle_seed": SHUFFLE_SEED_BASE + int(replicate),
                    "spearman_vs_real": float(rho) if np.isfinite(rho) else float("nan"),
                    "top10_overlap": len(real_top10 & top10),
                    "n_folds": int(len(wide)),
                }
            )
    table = pd.DataFrame(rows).sort_values(
        ["model", "replicate"], ignore_index=True
    )
    write_csv(table, REPORTS / "stage6i_replicate_spearman.csv")
    return table


def stage6c_reference() -> dict[str, float]:
    frame = pd.read_csv(REPORTS / "stage6c_shuffle.csv")
    return {
        str(row["model"]): float(row["mean_spearman"])
        for _, row in frame.iterrows()
    }


def shuffle_distribution(
    shuffle_folds: pd.DataFrame, replicates: pd.DataFrame
) -> pd.DataFrame:
    """H1: fold-level and replicate-level Spearman distributions."""
    reference = stage6c_reference()
    rows = []
    for model in MODELS:
        fold_values = shuffle_folds[
            shuffle_folds["model"] == model
        ]["spearman_vs_real"].to_numpy(dtype=float)
        replicate_values = replicates[
            replicates["model"] == model
        ]["spearman_vs_real"].to_numpy(dtype=float)
        for level, values in (
            ("fold", fold_values),
            ("replicate", replicate_values),
        ):
            share = float(np.mean(values < SHUFFLE_LEVEL))
            if level == "replicate":
                verdict = (
                    "failure is a shuffle artifact"
                    if share > 0.5
                    else "failure is reproducible"
                )
            else:
                verdict = ""
            rows.append(
                {
                    "model": model,
                    "model_label": MODEL_LABELS[model],
                    "level": level,
                    "n": int(len(values)),
                    "mean_spearman": float(np.mean(values)),
                    "sd_spearman": float(np.std(values, ddof=1))
                    if len(values) > 1
                    else float("nan"),
                    "median_spearman": float(np.median(values)),
                    "min_spearman": float(np.min(values)),
                    "max_spearman": float(np.max(values)),
                    "share_below_0.5": share,
                    "stage6c_reference_mean_spearman": reference[model]
                    if level == "fold"
                    else float("nan"),
                    "verdict": verdict,
                }
            )
    table = pd.DataFrame(rows)
    write_csv(table, REPORTS / "stage6i_shuffle_distribution.csv")
    return table


def null_importance_table(
    null_folds: pd.DataFrame,
    values: pd.DataFrame,
    features: list[str],
) -> pd.DataFrame:
    """Part B descriptive screen: real mean vs single-fold null distribution."""
    stage5b = pd.read_csv(STAGE5B_PATH)
    rows = []
    for model in MODELS:
        real_folds = real_fold_means(values, model, features)
        real_mean = real_folds.mean(axis=0)
        real_rank = real_mean.rank(ascending=False, method="min")
        null = null_folds[null_folds["model"] == model]
        null_mean = (
            null.groupby("feature")["null_mean_abs_shap"]
            .mean()
            .reindex(features)
        )
        null_rank = null_mean.rank(ascending=False, method="min")
        for feature in features:
            null_values = null[null["feature"] == feature][
                "null_mean_abs_shap"
            ].to_numpy(dtype=float)
            if not len(null_values):
                raise RuntimeError(f"no null values for {model} {feature}")
            p95 = float(np.percentile(null_values, NULL_PERCENTILE))
            real_fold_values = real_folds[feature].to_numpy(dtype=float)
            real = float(real_mean[feature])
            reference = stage5b[
                (stage5b["model"] == model) & (stage5b["feature"] == feature)
            ]
            stage5b_rank = (
                int(reference["rank_overall"].iloc[0]) if len(reference) else -1
            )
            stage5b_mean = (
                float(reference["mean_abs_shap"].iloc[0])
                if len(reference)
                else float("nan")
            )
            top10 = bool(0 < stage5b_rank <= 10)
            clears = bool(real > p95)
            rows.append(
                {
                    "model": model,
                    "model_label": MODEL_LABELS[model],
                    "feature": feature,
                    "domain": feature_to_domain().get(feature, ""),
                    "real_mean_abs_shap": real,
                    "real_fold_sd": float(np.std(real_fold_values, ddof=1)),
                    "real_rank": float(real_rank[feature]),
                    "null_mean_abs_shap": float(null_mean[feature]),
                    "null_p95_abs_shap": p95,
                    "null_max_abs_shap": float(np.max(null_values)),
                    "n_null": int(len(null_values)),
                    "n_real_folds_above_p95": int(
                        np.sum(real_fold_values > p95)
                    ),
                    "clears_null": clears,
                    "stage5b_rank": stage5b_rank,
                    "stage5b_mean_abs_shap": stage5b_mean,
                    "stage5b_top10": top10,
                    "top10_not_clearing": bool(top10 and not clears),
                    "screen_note": SCREEN_NOTE,
                }
            )
    table = pd.DataFrame(rows).sort_values(
        ["model", "real_rank", "feature"], ignore_index=True
    )
    write_csv(table, REPORTS / "stage6i_null_importance.csv")
    return table


def property_baseline_table(
    properties: pd.DataFrame,
    values: pd.DataFrame,
    null_folds: pd.DataFrame,
    features: list[str],
) -> pd.DataFrame:
    """Per-model feature table with label-free properties and both rankings."""
    rows = []
    for model in MODELS:
        real = real_importance(values, model, features)
        null = (
            null_folds[null_folds["model"] == model]
            .groupby("feature")["null_mean_abs_shap"]
            .mean()
            .reindex(features)
        )
        real_rank = real.rank(ascending=False, method="min")
        null_rank = null.rank(ascending=False, method="min")
        for feature in features:
            base = properties[properties["feature"] == feature].iloc[0].to_dict()
            base.update(
                {
                    "model": model,
                    "model_label": MODEL_LABELS[model],
                    "real_mean_abs_shap": float(real[feature]),
                    "real_rank": float(real_rank[feature]),
                    "null_mean_abs_shap": float(null[feature]),
                    "null_rank": float(null_rank[feature]),
                }
            )
            rows.append(base)
    table = pd.DataFrame(rows)
    table = table[
        [
            "model",
            "model_label",
            "feature",
            "domain",
            "kind",
            "n_encoded_columns",
            "variance_scaled",
            "prevalence_binary",
            "binary_positive_level",
            "mean_abs_corr_other",
            "real_mean_abs_shap",
            "real_rank",
            "null_mean_abs_shap",
            "null_rank",
        ]
    ].sort_values(["model", "real_rank", "feature"], ignore_index=True)
    write_csv(table, REPORTS / "stage6i_property_baseline.csv")
    return table


def property_associations(baseline: pd.DataFrame) -> pd.DataFrame:
    """Spearman of each numeric property with the real and shuffled rankings."""
    rows = []
    for model in MODELS:
        subset = baseline[baseline["model"] == model]
        for prop in (
            "n_encoded_columns",
            "variance_scaled",
            "prevalence_binary",
            "mean_abs_corr_other",
        ):
            mask = subset[prop].notna()
            for ranking, column in (
                ("real", "real_mean_abs_shap"),
                ("shuffled", "null_mean_abs_shap"),
            ):
                rho = spearmanr(
                    subset.loc[mask, prop], subset.loc[mask, column]
                ).statistic
                rows.append(
                    {
                        "model": model,
                        "model_label": MODEL_LABELS[model],
                        "property": prop,
                        "ranking": ranking,
                        "n_features": int(mask.sum()),
                        "spearman": float(rho)
                        if np.isfinite(rho)
                        else float("nan"),
                    }
                )
    table = pd.DataFrame(rows).sort_values(
        ["model", "ranking", "property"], ignore_index=True
    )
    write_csv(table, REPORTS / "stage6i_property_associations.csv")
    return table


def rank_design(properties: pd.DataFrame) -> pd.DataFrame:
    """Pre-declared rank regression design; fixed before seeing any result.

    Continuous predictors are rank-transformed.  Prevalence is zero-filled for
    non-binary features and paired with a binary indicator.  The three feature
    kinds enter as two dummies with numeric-continuous as the reference.
    """
    frame = properties.copy()
    for column in (
        "n_encoded_columns",
        "variance_scaled",
        "mean_abs_corr_other",
    ):
        frame[column + "_rank"] = frame[column].rank(method="average")
    frame["prevalence_binary_filled"] = frame["prevalence_binary"].fillna(0.0)
    frame["is_binary"] = frame["prevalence_binary"].notna().astype(float)
    frame["kind_numeric_binary"] = (
        frame["kind"] == "numeric_binary"
    ).astype(float)
    frame["kind_categorical_onehot"] = (
        frame["kind"] == "categorical_onehot"
    ).astype(float)
    frame["intercept"] = 1.0
    columns = [
        "intercept",
        "kind_numeric_binary",
        "kind_categorical_onehot",
        "is_binary",
        "prevalence_binary_filled",
        "n_encoded_columns_rank",
        "variance_scaled_rank",
        "mean_abs_corr_other_rank",
    ]
    return frame[columns]


def _fit_rank_regression(
    design: pd.DataFrame, importance: pd.Series, model: str, ranking: str
) -> tuple[dict, pd.DataFrame]:
    """OLS on ranks with explicit constant/perfect-collinearity dropping."""
    y = importance.rank(method="average").to_numpy(dtype=float)
    columns = list(design.columns)
    matrix = design.to_numpy(dtype=float)
    kept: list[int] = []
    dropped: list[tuple[str, str]] = []
    for index, column in enumerate(columns):
        if column != "intercept" and float(np.nanstd(matrix[:, index])) == 0.0:
            dropped.append((column, "constant"))
            continue
        trial = kept + [index]
        if np.linalg.matrix_rank(matrix[:, trial]) == len(trial):
            kept.append(index)
        else:
            dropped.append((column, "perfectly collinear"))
    kept_columns = [columns[index] for index in kept]
    X = matrix[:, kept]
    coefficients, *_ = np.linalg.lstsq(X, y, rcond=None)
    fitted = X @ coefficients
    sse = float(np.sum((y - fitted) ** 2))
    sst = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - sse / sst if sst > 0 else float("nan")
    has_intercept = "intercept" in kept_columns
    k = len(kept_columns) - (1 if has_intercept else 0)
    n = len(y)
    adjusted = (
        1.0 - (1.0 - r2) * (n - 1) / (n - k - 1)
        if n - k - 1 > 0
        else float("nan")
    )
    if k > 0 and n - k - 1 > 0 and 0.0 < r2 < 1.0:
        f_statistic = (r2 / k) / ((1.0 - r2) / (n - k - 1))
        f_p_value = float(f_distribution.sf(f_statistic, k, n - k - 1))
    else:
        f_statistic = float("nan")
        f_p_value = float("nan")
    rule_met = bool(
        np.isfinite(adjusted)
        and np.isfinite(f_p_value)
        and adjusted >= H2_ADJUSTED_R2
        and f_p_value < H2_F_P
    )
    summary = {
        "model": model,
        "model_label": MODEL_LABELS[model],
        "ranking": ranking,
        "n": n,
        "k_predictors": k,
        "r2": r2,
        "adjusted_r2": adjusted,
        "f_statistic": f_statistic,
        "f_p_value": f_p_value,
        "h2_rule_met": rule_met if ranking == "shuffled" else "",
        "dropped_predictors": "; ".join(
            f"{name} ({reason})" for name, reason in dropped
        ),
        "predictors": "; ".join(kept_columns),
    }
    coefficient_rows = []
    for name, value in zip(kept_columns, coefficients):
        coefficient_rows.append(
            {
                "model": model,
                "model_label": MODEL_LABELS[model],
                "ranking": ranking,
                "predictor": name,
                "coefficient": float(value),
                "status": "kept",
            }
        )
    for name, reason in dropped:
        coefficient_rows.append(
            {
                "model": model,
                "model_label": MODEL_LABELS[model],
                "ranking": ranking,
                "predictor": name,
                "coefficient": float("nan"),
                "status": reason,
            }
        )
    return summary, pd.DataFrame(coefficient_rows)


def write_precise_csv(frame: pd.DataFrame, path) -> None:
    """Preserve tiny regression p-values with 12 significant digits."""
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, float_format="%.12g")


def rank_regressions(
    properties: pd.DataFrame,
    values: pd.DataFrame,
    null_folds: pd.DataFrame,
    features: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """H2 on the shuffled ranking and H3 on the real ranking (descriptive)."""
    design = rank_design(properties)
    summaries = []
    coefficient_frames = []
    for model in MODELS:
        real = real_importance(values, model, features)
        null = (
            null_folds[null_folds["model"] == model]
            .groupby("feature")["null_mean_abs_shap"]
            .mean()
            .reindex(features)
        )
        for ranking, importance in (("shuffled", null), ("real", real)):
            summary, coefficients = _fit_rank_regression(
                design, importance, model, ranking
            )
            summaries.append(summary)
            coefficient_frames.append(coefficients)
    table = pd.DataFrame(summaries).sort_values(
        ["ranking", "model"], ignore_index=True
    )
    coefficients = pd.concat(coefficient_frames, ignore_index=True)
    write_precise_csv(table, REPORTS / "stage6i_rank_regression.csv")
    write_precise_csv(coefficients, REPORTS / "stage6i_rank_coefficients.csv")
    return table, coefficients


def hypothesis_verdicts(
    distribution: pd.DataFrame,
    regression: pd.DataFrame,
    null_importance: pd.DataFrame,
) -> pd.DataFrame:
    """Audit table for the pre-declared H1/H2/H3/Part-B statements."""
    rows = []
    for model in MODELS:
        replicate_row = distribution[
            (distribution["model"] == model)
            & (distribution["level"] == "replicate")
        ].iloc[0]
        rows.append(
            {
                "hypothesis": "H1",
                "model": model,
                "statistic": float(replicate_row["share_below_0.5"]),
                "threshold": "> 0.50",
                "met": bool(replicate_row["share_below_0.5"] > 0.5),
                "verdict": str(replicate_row["verdict"]),
                "note": (
                    "share of replicate-level Spearmans below 0.5; more than "
                    "half means the failure is a shuffle artifact"
                ),
            }
        )
    shuffled = regression[regression["ranking"] == "shuffled"]
    h2_met = all(
        _bool_text(value) == "True" for value in shuffled["h2_rule_met"]
    )
    rows.append(
        {
            "hypothesis": "H2",
            "model": "both",
            "statistic": float(shuffled["adjusted_r2"].min()),
            "threshold": "adjusted R2 >= 0.10 and F p < 0.05 in both models",
            "met": h2_met,
            "verdict": "confirmed" if h2_met else "refuted",
            "note": "minimum adjusted R2 across the two shuffled-ranking models",
        }
    )
    real = regression[regression["ranking"] == "real"]
    rows.append(
        {
            "hypothesis": "H3",
            "model": "both",
            "statistic": float(real["adjusted_r2"].min()),
            "threshold": "descriptive",
            "met": "",
            "verdict": "descriptive",
            "note": "real-ranking regression is reported without a pass/fail rule",
        }
    )
    for model in MODELS:
        subset = null_importance[null_importance["model"] == model]
        rows.append(
            {
                "hypothesis": "Part B",
                "model": model,
                "statistic": int(subset["clears_null"].sum()),
                "threshold": "descriptive screen",
                "met": "",
                "verdict": "descriptive",
                "note": (
                    f"{int(subset['clears_null'].sum())} of {len(subset)} "
                    "features have real mean above the null 95th percentile; "
                    "screening only"
                ),
            }
        )
    table = pd.DataFrame(rows)
    write_csv(table, REPORTS / "stage6i_hypothesis_verdicts.csv")
    return table


def plot_null_importance(null_importance: pd.DataFrame, path) -> None:
    """Two-panel real-vs-null figure; grayscale plus one blue accent, no red."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.edgecolor": COLORS["muted"],
            "axes.linewidth": 0.6,
            "axes.labelcolor": COLORS["ink"],
            "xtick.color": COLORS["ink"],
            "ytick.color": COLORS["ink"],
            "text.color": COLORS["ink"],
            "figure.facecolor": COLORS["paper"],
            "axes.facecolor": COLORS["paper"],
        }
    )
    fig, axes = plt.subplots(2, 1, figsize=(11.5, 15.0))
    for axis, model in zip(axes, MODELS):
        subset = null_importance[
            null_importance["model"] == model
        ].sort_values("real_mean_abs_shap", ascending=False)
        subset = subset.reset_index(drop=True)
        positions = np.arange(len(subset))
        axis.hlines(
            positions,
            0.0,
            subset["null_p95_abs_shap"].to_numpy(dtype=float),
            color=COLORS["band"],
            linewidth=5.0,
            alpha=0.60,
            zorder=1,
        )
        axis.scatter(
            subset["null_mean_abs_shap"].to_numpy(dtype=float),
            positions,
            s=11,
            color=COLORS["muted"],
            edgecolors="none",
            zorder=2,
        )
        axis.scatter(
            subset["real_mean_abs_shap"].to_numpy(dtype=float),
            positions,
            s=18,
            color=COLORS["ink"],
            edgecolors="none",
            zorder=3,
        )
        axis.set_yticks(positions)
        axis.set_yticklabels(subset["feature"], fontsize=6.2)
        axis.invert_yaxis()
        maximum = float(
            max(
                subset["real_mean_abs_shap"].max(),
                subset["null_p95_abs_shap"].max(),
            )
        )
        axis.set_xscale("symlog", linthresh=0.01)
        axis.set_xlim(left=0.0, right=max(0.05, maximum * 1.15))
        if maximum <= 0.12:
            ticks = [0.0, 0.01, 0.02, 0.05, 0.1]
        elif maximum <= 0.6:
            ticks = [0.0, 0.01, 0.1, 0.5]
        else:
            ticks = [0.0, 0.01, 0.1, 1.0]
        axis.set_xticks(ticks)
        axis.set_xticklabels([f"{tick:g}" for tick in ticks])
        axis.xaxis.set_minor_locator(NullLocator())
        axis.set_xlabel("Mean absolute SHAP (symmetric log scale)")
        axis.set_title(
            MODEL_LABELS[model],
            loc="left",
            fontsize=11.5,
            fontweight="bold",
            pad=8,
        )
        axis.grid(axis="x", color=COLORS["grid"], linewidth=0.5, alpha=0.85)
        axis.set_axisbelow(True)
        for spine in ("top", "right"):
            axis.spines[spine].set_visible(False)

    legend_handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=COLORS["ink"],
            markeredgecolor="none",
            markersize=6,
            label="Real mean |SHAP| (25 folds)",
        ),
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=COLORS["muted"],
            markeredgecolor="none",
            markersize=5,
            label="Null mean",
        ),
        plt.Line2D(
            [0],
            [0],
            color=COLORS["band"],
            linewidth=6,
            alpha=0.7,
            label="Null 95th percentile",
        ),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=8.5,
        bbox_to_anchor=(0.5, 0.015),
    )
    fig.suptitle(
        "Stage 6i null reference: real SHAP importance against shuffled-label importance",
        fontsize=13,
        fontweight="bold",
        x=0.02,
        ha="left",
    )
    fig.text(
        0.02,
        0.945,
        "Features are sorted by real mean |SHAP| within each model. "
        "The band is the 95th percentile of 250 single-fold null values. "
        "Screening only, not a significance test.",
        fontsize=7.6,
        color=COLORS["muted"],
        ha="left",
    )
    fig.tight_layout(rect=(0.01, 0.035, 0.995, 0.93))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, facecolor=COLORS["paper"])
    plt.close(fig)


def _read_report_csv(name: str) -> pd.DataFrame:
    path = REPORTS / name
    if not path.exists():
        raise RuntimeError(f"missing Stage 6i report table: {path}")
    return pd.read_csv(path)


def _fmt(value, digits: int = 3) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "NA"
    if not np.isfinite(number):
        return "NA"
    return f"{number:.{digits}f}"


def _pct(value, digits: int = 1) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "NA"
    if not np.isfinite(number):
        return "NA"
    return f"{100.0 * number:.{digits}f}%"


def _fmt_p(value) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "NA"
    if not np.isfinite(number):
        return "NA"
    if number == 0.0:
        return "<1e-300"
    if number < 0.0001:
        return f"{number:.2e}"
    return f"{number:.4f}"


def _markdown_table(headers: list[str], rows: list[list[str]]) -> list[str]:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return lines


def _bool_text(value) -> str:
    return "True" if str(value).strip().lower() in {"true", "1", "1.0"} else "False"


def _bool_series(series: pd.Series) -> pd.Series:
    return series.map(lambda value: _bool_text(value) == "True").astype(bool)


def render_readme_section() -> str:
    """Render the Stage 6i README section; every empirical number is from CSVs."""
    distribution = _read_report_csv("stage6i_shuffle_distribution.csv")
    baseline = _read_report_csv("stage6i_property_baseline.csv")
    associations = _read_report_csv("stage6i_property_associations.csv")
    regression = _read_report_csv("stage6i_rank_regression.csv")
    null_importance = _read_report_csv("stage6i_null_importance.csv")
    verdicts = _read_report_csv("stage6i_hypothesis_verdicts.csv")
    checks = _read_report_csv("stage6c_checks.csv")

    if distribution.empty or regression.empty or null_importance.empty:
        raise RuntimeError("Stage 6i report tables are unexpectedly empty")

    def recorded_check(name: str) -> tuple[float, bool]:
        match = checks[checks["check"] == name]
        if match.empty:
            raise RuntimeError(f"missing Stage 6c check row: {name}")
        return (
            float(match["value"].iloc[0]),
            _bool_text(match["passed"].iloc[0]) == "True",
        )

    logreg_value, logreg_passed = recorded_check(
        "shuffle_ranking_below_real_logreg"
    )
    forest_value, forest_passed = recorded_check(
        "shuffle_ranking_below_real_random_forest"
    )
    if logreg_passed or forest_passed:
        raise RuntimeError(
            "Stage 6c shuffle-ranking rows are no longer failed; refusing to "
            "render the Stage 6i section against a changed record"
        )

    fold = distribution[distribution["level"] == "fold"].set_index("model")
    replicate = distribution[distribution["level"] == "replicate"].set_index(
        "model"
    )
    h1_rows = verdicts[verdicts["hypothesis"] == "H1"].set_index("model")
    h2_row = verdicts[verdicts["hypothesis"] == "H2"].iloc[0]
    h2_met = _bool_text(h2_row["met"]) == "True"
    shuffled = regression[regression["ranking"] == "shuffled"].set_index("model")
    real = regression[regression["ranking"] == "real"].set_index("model")

    n_features = int(baseline[baseline["model"] == "logreg"].shape[0])
    kind_counts = (
        baseline[baseline["model"] == "logreg"]["kind"].value_counts().to_dict()
    )
    n_replicates = int(replicate["n"].min())
    n_fold_shuffles = int(fold["n"].min())
    n_encoded = int(
        baseline[baseline["model"] == "logreg"]["n_encoded_columns"].sum()
    )

    lines: list[str] = [
        "## Stage 6i - Null reference for SHAP rankings",
        "",
        "**This section was added after seeing the two Stage 6c shuffle-ranking "
        "failures. It does not reclassify them.** The Stage 6c checks "
        f"`shuffle_ranking_below_real_logreg = {logreg_value:.9f}` and "
        f"`shuffle_ranking_below_real_random_forest = {forest_value:.9f}` both "
        "recorded `passed = False` against the unchanged `< 0.5` threshold and "
        "seed 42. **Both remain failed.** No Stage 6c threshold, seed, check, "
        "source file, or output was changed by Stage 6i.",
        "",
        "**Pre-declaration amended before results, after the Holm floor was "
        "found (min Holm p = 54/101).** The original plan used 100 null draws, "
        "empirical p-values and a Holm adjustment over 54 features. With 100 "
        "null draws the smallest attainable raw p was 1/101 and the smallest "
        "attainable Holm p was 54/101, so no feature could ever clear 0.05. "
        "Before any Stage 6i result existed, Part B was replaced by the "
        "descriptive screen below (no p-values, no Holm), H2 was strengthened "
        "to require adjusted R2 >= 0.10 **and** an overall regression F-test "
        "p < 0.05, and H1 was changed to 10 full replicates with a "
        "replicate-level verdict rule. These amendments are recorded here, not "
        "presented as pre-registration.",
        "",
        "### Protocol",
        "",
        f"- {n_replicates} full label-shuffle replicates per model x 25 outer "
        f"folds = {n_fold_shuffles} fold-shuffles per model "
        f"({2 * n_fold_shuffles} total). One shuffle seed per replicate is "
        "applied to the fit rows of every outer fold; test rows and test "
        "labels are never shuffled or fitted.",
        "- The fit subset, per-fold best parameters, pipeline, SHAP extraction "
        "and one-hot aggregation are the Stage 6c protocol: 75% of each outer "
        "training fold, fixed fold parameters, mean absolute SHAP on the "
        "fold's test rows, and the same 25 repeated stratified outer splits.",
        "- Stage 6c's 0.548 / 0.567 are means of 125 fold-level Spearman "
        "correlations (25 folds x 5 shuffles), not global ranking "
        "correlations. Stage 6i reports the same fold-level statistic over "
        f"{n_fold_shuffles} fold-shuffles and a new replicate-level statistic: "
        "the replicate-mean ranking across all 25 folds versus the real "
        "25-fold mean ranking.",
        f"- Feature space: {n_features} effective features "
        f"({kind_counts.get('numeric_continuous', 0)} numeric continuous, "
        f"{kind_counts.get('numeric_binary', 0)} numeric binary, "
        f"{kind_counts.get('categorical_onehot', 0)} one-hot categorical), "
        f"{n_encoded} encoded columns after label-free one-hot encoding. "
        "`Exertional CP` remains dropped as constant.",
        "",
        "### H1 - Is the failed check a shuffle artifact?",
        "",
    ]

    h1_table_rows: list[list[str]] = []
    for model in MODELS:
        fold_row = fold.loc[model]
        replicate_row = replicate.loc[model]
        h1_table_rows.append(
            [
                MODEL_LABELS[model],
                "fold",
                str(int(fold_row["n"])),
                _fmt(fold_row["mean_spearman"]),
                _fmt(fold_row["sd_spearman"]),
                _fmt(fold_row["min_spearman"]),
                _fmt(fold_row["max_spearman"]),
                _pct(fold_row["share_below_0.5"]),
                f"{_fmt(fold_row['stage6c_reference_mean_spearman'])} (Stage 6c)",
            ]
        )
        h1_table_rows.append(
            [
                MODEL_LABELS[model],
                "replicate",
                str(int(replicate_row["n"])),
                _fmt(replicate_row["mean_spearman"]),
                _fmt(replicate_row["sd_spearman"]),
                _fmt(replicate_row["min_spearman"]),
                _fmt(replicate_row["max_spearman"]),
                _pct(replicate_row["share_below_0.5"]),
                str(replicate_row["verdict"]),
            ]
        )
    lines.extend(
        _markdown_table(
            [
                "Model",
                "Level",
                "n",
                "Mean",
                "SD",
                "Min",
                "Max",
                "Share < 0.5",
                "Stage 6c / verdict",
            ],
            h1_table_rows,
        )
    )
    lines.append("")

    artifact_models = [
        model
        for model in MODELS
        if "artifact" in str(replicate.loc[model, "verdict"])
    ]
    reproducible_models = [
        model
        for model in MODELS
        if "reproducible" in str(replicate.loc[model, "verdict"])
    ]
    if len(artifact_models) == len(MODELS):
        h1_overall = "The failure is a shuffle artifact in both models."
    elif len(reproducible_models) == len(MODELS):
        h1_overall = "The failure is reproducible in both models."
    else:
        h1_overall = (
            "The verdict differs by model: "
            + "; ".join(
                f"{MODEL_LABELS[model]} = {replicate.loc[model, 'verdict']}"
                for model in MODELS
            )
            + "."
        )
    lines.extend(
        [
            "The pre-declared H1 rule: the failure is a shuffle artifact "
            "**only if more than 50% of replicate-level Spearmans are below "
            "0.5**; otherwise it is reproducible. "
            f"{h1_overall} The Stage 6i fold-level mean "
            f"({_fmt(fold.loc['logreg', 'mean_spearman'])} LogReg, "
            f"{_fmt(fold.loc['random_forest', 'mean_spearman'])} RandomForest) "
            "is the statistic directly comparable to Stage 6c's "
            f"{_fmt(fold.loc['logreg', 'stage6c_reference_mean_spearman'])} / "
            f"{_fmt(fold.loc['random_forest', 'stage6c_reference_mean_spearman'])} "
            "and closely matches it. The replicate-level mean "
            f"({_fmt(replicate.loc['logreg', 'mean_spearman'])} LogReg, "
            f"{_fmt(replicate.loc['random_forest', 'mean_spearman'])} "
            "RandomForest) is a new, lower-noise statistic and is the one used "
            "for the pre-declared verdict. "
            + (
                "It remains above 0.5 in every replicate of both models."
                if min(
                    float(replicate.loc[model, "min_spearman"])
                    for model in MODELS
                )
                > 0.5
                else "The lowest replicate-level Spearman was "
                f"{_fmt(min(float(replicate.loc[model, 'min_spearman']) for model in MODELS))}."
            ),
            "",
            "### H2 - Label-free property baseline",
            "",
            "The property baseline uses **no labels**. For every feature it "
            "records: kind (numeric continuous, numeric binary, or one-hot "
            "categorical); the number of encoded columns; the variance of the "
            "scaled column (1 for standardized numeric columns by construction, "
            "and the mean of p(1-p) over one-hot levels); binary prevalence "
            "(positive level documented, zero-filled for non-binary features); "
            "and the mean absolute Pearson correlation with columns of other "
            "features. The response is the feature rank; continuous predictors "
            "are rank-transformed, kind enters as two dummies with numeric "
            "continuous as the reference, and prevalence is paired with a "
            "binary indicator.",
            "",
        ]
    )

    h2_table_rows: list[list[str]] = []
    for ranking, frame, label in (
        ("shuffled", shuffled, "shuffled"),
        ("real", real, "real"),
    ):
        for model in MODELS:
            row = frame.loc[model]
            h2_table_rows.append(
                [
                    label,
                    MODEL_LABELS[model],
                    str(int(row["n"])),
                    str(int(row["k_predictors"])),
                    _fmt(row["r2"]),
                    _fmt(row["adjusted_r2"]),
                    _fmt(row["f_statistic"]),
                    _fmt_p(row["f_p_value"]),
                    _bool_text(row["h2_rule_met"]) if ranking == "shuffled" else "",
                ]
            )
    lines.extend(
        _markdown_table(
            [
                "Ranking",
                "Model",
                "n",
                "k",
                "R2",
                "Adjusted R2",
                "F",
                "F p",
                "H2 rule met",
            ],
            h2_table_rows,
        )
    )
    lines.append("")

    dropped_text = []
    for model in MODELS:
        text = str(shuffled.loc[model, "dropped_predictors"]).strip()
        dropped_text.append(
            f"{MODEL_LABELS[model]}: {text if text and text != 'nan' else 'none'}"
        )
    lines.extend(
        [
            "Dropped predictors (constant or perfectly collinear in the "
            "design): " + "; ".join(dropped_text) + ".",
            "",
        ]
    )

    logreg_adj = float(shuffled.loc["logreg", "adjusted_r2"])
    forest_adj = float(shuffled.loc["random_forest", "adjusted_r2"])
    logreg_fp = float(shuffled.loc["logreg", "f_p_value"])
    forest_fp = float(shuffled.loc["random_forest", "f_p_value"])
    strongest = []
    for model in MODELS:
        subset = associations[
            (associations["model"] == model)
            & (associations["ranking"] == "shuffled")
        ]
        best = subset.loc[subset["spearman"].abs().idxmax()]
        strongest.append(
            f"{MODEL_LABELS[model]} {best['property']} = "
            f"{_fmt(best['spearman'])} (n={int(best['n_features'])})"
        )
    if h2_met:
        lines.extend(
            [
                f"H2 is **confirmed**: adjusted R2 = {_fmt(logreg_adj)} "
                f"(LogReg) and {_fmt(forest_adj)} (RandomForest), with overall "
                f"F-test p = {_fmt_p(logreg_fp)} and {_fmt_p(forest_fp)}. "
                "Both models meet the pre-declared rule. The shuffled ranking "
                "is strongly associated with coarse label-free properties; the "
                "strongest univariate associations with it are "
                + "; ".join(strongest)
                + ". Because the real ranking shows a similar association (H3 "
                "below), the Stage 6c failure is consistent with both rankings "
                "being shaped by structural feature properties rather than by "
                "label-specific signal alone. This is an association from 54 "
                "features, not proof of cause; the Stage 6c check was not "
                "changed.",
                "",
            ]
        )
    else:
        lines.extend(
            [
                f"H2 is **refuted**: adjusted R2 = {_fmt(logreg_adj)} "
                f"(LogReg) and {_fmt(forest_adj)} (RandomForest), with overall "
                f"F-test p = {_fmt_p(logreg_fp)} and {_fmt_p(forest_fp)}. "
                "The label-free property baseline does not meet the "
                "pre-declared rule, so the Stage 6c failure remains "
                "**unexplained** by this analysis. No cause is invented.",
                "",
            ]
        )

    logreg_real_adj = float(real.loc["logreg", "adjusted_r2"])
    forest_real_adj = float(real.loc["random_forest", "adjusted_r2"])
    logreg_real_fp = float(real.loc["logreg", "f_p_value"])
    forest_real_fp = float(real.loc["random_forest", "f_p_value"])
    lines.extend(
        [
            "H3 is descriptive only. On the **real** ranking, adjusted R2 = "
            f"{_fmt(logreg_real_adj)} (LogReg) and {_fmt(forest_real_adj)} "
            f"(RandomForest), with F-test p = {_fmt_p(logreg_real_fp)} and "
            f"{_fmt_p(forest_real_fp)}. The same coarse properties are "
            "therefore compared with the ranking the explanation is meant to "
            "recover; no pass/fail rule is attached.",
            "",
            "Property Spearman correlations (real and shuffled rankings):",
            "",
        ]
    )

    assoc_pivot = associations.pivot_table(
        index=["model", "ranking"], columns="property", values="spearman"
    )
    assoc_rows: list[list[str]] = []
    property_order = (
        "n_encoded_columns",
        "variance_scaled",
        "prevalence_binary",
        "mean_abs_corr_other",
    )
    for model in MODELS:
        for ranking in ("real", "shuffled"):
            row = assoc_pivot.loc[(model, ranking)]
            assoc_rows.append(
                [MODEL_LABELS[model], ranking]
                + [_fmt(row.get(prop, np.nan)) for prop in property_order]
            )
    lines.extend(
        _markdown_table(
            [
                "Model",
                "Ranking",
                "n encoded cols",
                "Scaled variance",
                "Binary prevalence",
                "Mean abs corr other",
            ],
            assoc_rows,
        )
    )
    lines.extend(["", "### Part B - Null-importance screen (added after seeing the shuffle failures)", ""])
    lines.extend(
        [
            "**Screening, not a significance test; conservative because a "
            "25-fold mean is compared with single-fold null values.** For each "
            "model and feature, the table reports the real mean absolute SHAP "
            "(mean over 25 folds), the null mean, the null 95th percentile over "
            "the single-fold null values, n_null, and `clears_null = real_mean "
            "> null_p95`. It also reports how many of the 25 real fold-level "
            "importances exceed the null 95th percentile. There are no "
            "p-values and no Holm adjustment.",
            "",
        ]
    )

    partb_rows: list[list[str]] = []
    for model in MODELS:
        subset = null_importance[null_importance["model"] == model]
        clears = _bool_series(subset["clears_null"])
        top10 = _bool_series(subset["stage5b_top10"])
        missing = subset[top10 & ~clears]["feature"].tolist()
        survivors_not_top10 = subset[clears & ~top10]["feature"].tolist()
        partb_rows.append(
            [
                MODEL_LABELS[model],
                str(len(subset)),
                str(int(clears.sum())),
                str(int(top10.sum())),
                str(len(missing)),
                ", ".join(missing) if missing else "none",
                ", ".join(survivors_not_top10) if survivors_not_top10 else "none",
            ]
        )
    lines.extend(
        _markdown_table(
            [
                "Model",
                "Features",
                "Clear null",
                "Stage 5b top-10",
                "Top-10 not clearing",
                "Top-10 features not clearing",
                "Clear but not Stage 5b top-10",
            ],
            partb_rows,
        )
    )
    lines.append("")

    top_rows: list[list[str]] = []
    for model in MODELS:
        subset = null_importance[null_importance["model"] == model].sort_values(
            "real_mean_abs_shap", ascending=False
        )
        for _, row in subset.head(5).iterrows():
            top_rows.append(
                [
                    MODEL_LABELS[model],
                    str(row["feature"]),
                    _fmt(row["real_mean_abs_shap"], 4),
                    _fmt(row["null_mean_abs_shap"], 4),
                    _fmt(row["null_p95_abs_shap"], 4),
                    _bool_text(row["clears_null"]),
                    str(int(row["stage5b_rank"])),
                ]
            )
    lines.extend(
        [
            "Top five features by real importance in each model (full table in "
            "`reports/stage6i_null_importance.csv`):",
            "",
        ]
    )
    lines.extend(
        _markdown_table(
            [
                "Model",
                "Feature",
                "Real mean",
                "Null mean",
                "Null p95",
                "Clears null",
                "Stage 5b rank",
            ],
            top_rows,
        )
    )
    lines.append("")

    logreg_partb = null_importance[null_importance["model"] == "logreg"]
    forest_partb = null_importance[
        null_importance["model"] == "random_forest"
    ]
    logreg_clear = int(_bool_series(logreg_partb["clears_null"]).sum())
    forest_clear = int(_bool_series(forest_partb["clears_null"]).sum())
    logreg_missing = logreg_partb[
        _bool_series(logreg_partb["top10_not_clearing"])
    ]["feature"].tolist()
    forest_missing = forest_partb[
        _bool_series(forest_partb["top10_not_clearing"])
    ]["feature"].tolist()
    survivor_text = []
    for model in MODELS:
        subset = null_importance[null_importance["model"] == model]
        clears = _bool_series(subset["clears_null"])
        top10 = _bool_series(subset["stage5b_top10"])
        in_top10 = subset[clears & top10]["feature"].tolist()
        other = subset[clears & ~top10]["feature"].tolist()
        survivor_text.append(
            f"{MODEL_LABELS[model]} survivors in Stage 5b top-10 = "
            f"{', '.join(in_top10) if in_top10 else 'none'}; survivors not "
            f"in Stage 5b top-10 = {', '.join(other) if other else 'none'}"
        )
    lines.extend(
        [
            f"The screen clears {logreg_clear}/{len(logreg_partb)} LogReg "
            f"features and {forest_clear}/{len(forest_partb)} RandomForest "
            "features. Stage 5b top-10 features that do **not** clear the null "
            f"95th percentile: LogReg = "
            f"{', '.join(logreg_missing) if logreg_missing else 'none'}; "
            f"RandomForest = "
            f"{', '.join(forest_missing) if forest_missing else 'none'}. "
            "Survivor comparison with the Stage 5b top-10 lists: "
            + "; ".join(survivor_text)
            + ". Because a 25-fold mean is compared with single-fold null values, "
            "this screen is conservative and is not evidence that the "
            "remaining features are unimportant.",
            "",
            "### Five-line summary",
            "",
            f"1. The Stage 6c shuffle-ranking checks failed "
            f"({logreg_value:.6f} LogReg, {forest_value:.6f} RandomForest) and "
            "remain failed; the `< 0.5` threshold, seed 42, check code and "
            "Stage 6c outputs are unchanged.",
            f"2. H1: over {n_replicates} replicates per model, fold-level mean "
            f"Spearman was {_fmt(fold.loc['logreg', 'mean_spearman'])} "
            f"(LogReg) and {_fmt(fold.loc['random_forest', 'mean_spearman'])} "
            f"(RandomForest); replicate-level share below 0.5 was "
            f"{_pct(replicate.loc['logreg', 'share_below_0.5'])} and "
            f"{_pct(replicate.loc['random_forest', 'share_below_0.5'])}, so "
            f"{h1_overall.lower()}",
            f"3. H2 is {'confirmed' if h2_met else 'refuted'}: adjusted R2 = "
            f"{_fmt(logreg_adj)} (LogReg) and {_fmt(forest_adj)} "
            f"(RandomForest), with overall F-test p = {_fmt_p(logreg_fp)} and "
            f"{_fmt_p(forest_fp)}; the shuffled ranking is "
            + (
                "strongly associated with coarse label-free properties, and "
                "the real ranking shows a similar association."
                if h2_met
                else "**unexplained** by the label-free property baseline."
            ),
            f"4. Part B is a descriptive screen, not a significance test: "
            f"{logreg_clear}/{len(logreg_partb)} LogReg and "
            f"{forest_clear}/{len(forest_partb)} RandomForest features clear "
            "the null 95th percentile; "
            f"{len(logreg_missing)} LogReg and {len(forest_missing)} "
            "RandomForest Stage 5b top-10 features do not clear it.",
            "5. Stage 6i is post-hoc and additive; no Stage 6c file, threshold, "
            "seed or check was changed, and no Stage 6i result is a "
            "significance test.",
            "",
            "### Limitations",
            "",
            "- Post-hoc: this analysis was added after the Stage 6c failures "
            "were seen, so it cannot reclassify those checks.",
            "- Replicate-level Spearman is a global ranking correlation over "
            "25 folds; fold-level values are not independent.",
            "- Part B compares a 25-fold mean with single-fold null values, "
            "which is deliberately conservative. It has no p-values and no "
            "multiplicity adjustment.",
            "- The property baseline is coarse and label-free; an association "
            "is not a causal explanation.",
            "- Stage 5b top-10 membership is used only for comparison. Real "
            "Stage 6i rankings come from the Stage 6c SHAP cache, whose mean "
            "absolute SHAP differs slightly from Stage 5b.",
            "- No new data were collected; this is a re-analysis of the same "
            "303 ZAS rows.",
            "",
            "### Outputs",
            "",
            "- `reports/stage6i_shuffle_distribution.csv` - H1 fold-level and "
            "replicate-level distributions.",
            "- `reports/stage6i_property_baseline.csv` - label-free properties "
            "and real/shuffled ranks.",
            "- `reports/stage6i_property_associations.csv` - property Spearman "
            "correlations.",
            "- `reports/stage6i_rank_regression.csv` and "
            "`stage6i_rank_coefficients.csv` - H2/H3 rank regressions.",
            "- `reports/stage6i_null_importance.csv` - Part B screen, "
            "including the Stage 5b top-10 comparison.",
            "- `reports/stage6i_shuffle_folds.csv`, "
            "`stage6i_null_folds.csv` and `stage6i_replicate_spearman.csv` - "
            "raw audit tables.",
            "- `figures/stage6i_null_importance.png` - real importance versus "
            "the null 95th percentile band.",
            "",
            "Run the full analysis with "
            "`.venv/Scripts/python.exe -m src.stage6i`, regenerate this "
            "section with `--write-readme`, and run `--smoke` first for "
            "timings. Tests recompute the tables from the saved CSVs.",
        ]
    )
    return "\n".join(lines)


def write_readme_section() -> None:
    """Insert or replace the generated Stage 6i section in README.md."""
    section = render_readme_section().strip()
    raw = README_PATH.read_bytes()
    newline = "\r\n" if b"\r\n" in raw else "\n"
    text = raw.decode("utf-8").replace("\r\n", "\n")
    block = f"{STAGE6I_START}\n{section}\n{STAGE6I_END}"
    if STAGE6I_START in text and STAGE6I_END in text:
        before, remainder = text.split(STAGE6I_START, 1)
        _, after = remainder.split(STAGE6I_END, 1)
        after = after.lstrip("\n")
        updated = before.rstrip("\n") + "\n\n" + block
        if after:
            updated += "\n\n" + after
        updated += "\n"
    else:
        marker = "## Reproducibility"
        index = text.find(marker)
        if index < 0:
            raise RuntimeError(
                f"cannot locate {marker!r} in {README_PATH} to insert Stage 6i"
            )
        before = text[:index].rstrip("\n")
        after = text[index:]
        updated = before + "\n\n" + block + "\n\n" + after
        if not updated.endswith("\n"):
            updated += "\n"
    README_PATH.write_bytes(updated.replace("\n", newline).encode("utf-8"))
    print(
        f"[readme] wrote Stage 6i section to {README_PATH} "
        f"({len(section.splitlines())} lines)",
        flush=True,
    )


def smoke(
    X: pd.DataFrame,
    y: pd.Series,
    values: pd.DataFrame,
    folds: pd.DataFrame,
    features: list[str],
) -> None:
    """Time five fold-shuffle jobs per model; write nothing to reports."""
    check_data_hashes()
    print(
        "\nStage 6i smoke test: 5 fold-shuffle jobs per model; no reports written."
    )
    splits = outer_splits(X, y)
    params = fold_parameter_map(folds)
    projections: dict[str, float] = {}
    for model in MODELS:
        real_folds = real_fold_means(values, model, features)
        job_times: list[float] = []
        started = time.perf_counter()
        for split_index in range(SMOKE_JOBS):
            job_started = time.perf_counter()
            run_one_shuffle(
                X,
                y,
                splits,
                params,
                model,
                split_index,
                replicate=0,
                features=features,
                real_fold_row=real_folds.iloc[split_index].to_numpy(),
            )
            job_times.append(time.perf_counter() - job_started)
        elapsed = time.perf_counter() - started
        per_job = elapsed / SMOKE_JOBS
        projected_250 = per_job * 250
        projected_100 = per_job * 100
        projections[model] = projected_250
        print(
            f"[smoke] {MODEL_LABELS[model]:<14} {elapsed:7.1f}s total; "
            f"{per_job:6.2f}s/job; min {min(job_times):.2f}s, "
            f"max {max(job_times):.2f}s",
            flush=True,
        )
        print(
            f"[smoke] {MODEL_LABELS[model]:<14} projected 250 fold-shuffles: "
            f"{projected_250 / 60:6.1f} min; 100 fold-shuffles: "
            f"{projected_100 / 60:6.1f} min",
            flush=True,
        )
    slowest = max(projections, key=projections.get)
    if projections[slowest] > RUNTIME_LIMIT_SECONDS:
        print(
            f"\n[smoke] {MODEL_LABELS[slowest]} projects above the "
            f"{RUNTIME_LIMIT_SECONDS / 60:.0f} min/model limit. "
            "Use 4 replicates (100 fold-shuffles per model) and record that "
            "choice in the run metadata.",
            flush=True,
        )
    else:
        print(
            f"\n[smoke] All models project within the "
            f"{RUNTIME_LIMIT_SECONDS / 60:.0f} min/model limit. "
            "Use 10 replicates (250 fold-shuffles per model).",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 6i: post-hoc null reference for the Stage 6c SHAP ranking checks."
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="time 5 fold-shuffle jobs per model; write no reports",
    )
    parser.add_argument(
        "--replicates",
        type=int,
        default=N_REPLICATES,
        help=f"full label-shuffle replicates per model (default {N_REPLICATES})",
    )
    parser.add_argument(
        "--reuse",
        action="store_true",
        help="reuse complete replicate checkpoints from the raw audit tables",
    )
    parser.add_argument(
        "--reports-only",
        action="store_true",
        help="rebuild report tables and figure from the raw audit CSVs",
    )
    parser.add_argument(
        "--write-readme",
        action="store_true",
        help="insert or replace the generated Stage 6i README section",
    )
    parser.add_argument(
        "--skip-figures",
        action="store_true",
        help="skip the Stage 6i figure",
    )
    args = parser.parse_args()

    check_data_hashes()
    ensure_dirs()

    if args.write_readme:
        write_readme_section()
        return

    X, y, _ = load_zas()
    values, folds = load_cache()
    features = effective_feature_list()

    if args.smoke:
        smoke(X, y, values, folds, features)
        return

    if args.reports_only:
        shuffle_path = REPORTS / "stage6i_shuffle_folds.csv"
        null_path = REPORTS / "stage6i_null_folds.csv"
        if not shuffle_path.exists() or not null_path.exists():
            raise RuntimeError(
                "--reports-only requires the raw audit tables "
                "stage6i_shuffle_folds.csv and stage6i_null_folds.csv"
            )
        print("Stage 6i: rebuilding report tables from raw audit CSVs")
        shuffle_folds = pd.read_csv(shuffle_path)
        null_folds = pd.read_csv(null_path)
        started = time.perf_counter()
    else:
        if args.replicates < 1:
            parser.error("--replicates must be positive")
        if args.replicates > 20:
            parser.error("--replicates above 20 is not supported")
        started = time.perf_counter()
        print("Stage 6i: null reference for SHAP rankings")
        shuffle_folds, null_folds = run_shuffle_analysis(
            X,
            y,
            values,
            folds,
            features,
            replicates=args.replicates,
            reuse=args.reuse,
        )
    replicates = replicate_table(shuffle_folds, null_folds, values, features)
    distribution = shuffle_distribution(shuffle_folds, replicates)

    properties = property_table(X, features)
    baseline = property_baseline_table(
        properties, values, null_folds, features
    )
    associations = property_associations(baseline)
    regression, _ = rank_regressions(
        properties, values, null_folds, features
    )
    null_table = null_importance_table(null_folds, values, features)
    verdicts = hypothesis_verdicts(distribution, regression, null_table)

    if not args.skip_figures:
        plot_null_importance(
            null_table, FIGURES / "stage6i_null_importance.png"
        )
        print(
            f"[saved] figure {FIGURES / 'stage6i_null_importance.png'}",
            flush=True,
        )

    runtime = time.perf_counter() - started
    if not args.reports_only:
        if args.replicates == N_REPLICATES:
            selection = (
                "10 replicates selected after the smoke timing was within the "
                "30 min/model limit"
            )
        elif args.replicates == FALLBACK_REPLICATES:
            selection = (
                "4 replicates selected because the smoke projection exceeded "
                "the 30 min/model limit"
            )
        else:
            selection = f"{args.replicates} replicates requested explicitly"
        metadata = pd.DataFrame(
            [
                {"key": "replicates_used", "value": str(args.replicates)},
                {
                    "key": "fold_shuffles_per_model",
                    "value": str(args.replicates * 25),
                },
                {"key": "models", "value": ",".join(MODELS)},
                {"key": "seed", "value": str(SEED)},
                {"key": "shuffle_seed_base", "value": str(SHUFFLE_SEED_BASE)},
                {"key": "replicate_selection", "value": selection},
                {"key": "runtime_seconds", "value": f"{runtime:.3f}"},
                {"key": "n_features", "value": str(len(features))},
            ]
        )
        write_csv(metadata, REPORTS / "stage6i_run_metadata.csv")

    print_table("H1 shuffle distribution", distribution)
    print_table("H2/H3 rank regressions", regression)
    print_table(
        "Part B null screen (top 10 per model)",
        null_table.groupby("model", sort=False).head(10),
    )
    print_table("Hypothesis verdicts", verdicts)

    logreg_fold = distribution[
        (distribution["model"] == "logreg") & (distribution["level"] == "fold")
    ].iloc[0]
    forest_fold = distribution[
        (distribution["model"] == "random_forest")
        & (distribution["level"] == "fold")
    ].iloc[0]
    logreg_rep = distribution[
        (distribution["model"] == "logreg")
        & (distribution["level"] == "replicate")
    ].iloc[0]
    forest_rep = distribution[
        (distribution["model"] == "random_forest")
        & (distribution["level"] == "replicate")
    ].iloc[0]
    h2 = verdicts[verdicts["hypothesis"] == "H2"].iloc[0]
    logreg_null = null_table[null_table["model"] == "logreg"]
    forest_null = null_table[null_table["model"] == "random_forest"]
    print_summary(
        [
            "The Stage 6c shuffle-ranking checks failed and remain failed; "
            "the < 0.5 threshold, seed 42, check code and Stage 6c outputs "
            "were not changed.",
            f"H1: fold-level mean Spearman {logreg_fold['mean_spearman']:.3f} "
            f"(LogReg) and {forest_fold['mean_spearman']:.3f} "
            f"(RandomForest); replicate-level share below 0.5 "
            f"{logreg_rep['share_below_0.5']:.1%} and "
            f"{forest_rep['share_below_0.5']:.1%}; "
            f"LogReg {logreg_rep['verdict']}, RandomForest "
            f"{forest_rep['verdict']}.",
            f"H2 is {h2['verdict']}: minimum adjusted R2 "
            f"{float(regression[regression['ranking'] == 'shuffled']['adjusted_r2'].min()):.3f}; "
            "see the regression table for both models and F-test p-values.",
            f"Part B descriptive screen: "
            f"{int(logreg_null['clears_null'].sum())}/{len(logreg_null)} "
            f"LogReg and {int(forest_null['clears_null'].sum())}/"
            f"{len(forest_null)} RandomForest features clear the null 95th "
            "percentile; no p-values or Holm adjustment are reported.",
            "Stage 6i is post-hoc and additive; no Stage 6c file, threshold, "
            "seed or check was changed, and no Stage 6i result is a "
            "significance test.",
        ]
    )
    print(f"\nTotal runtime: {runtime:.1f}s")
    print(f"Reports: {REPORTS}")
    print(f"Figure: {FIGURES / 'stage6i_null_importance.png'}")


if __name__ == "__main__":
    main()
