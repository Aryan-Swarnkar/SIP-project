"""Stage 5b: SHAP explanations and their stability.

WHAT this stage does
- Uses ZAS set D (all four clinical domains) and the Stage 2 cleaning.
- Recreates the 25 Stage 2 outer folds (repeated stratified 5-fold x 5, seed 42).
- Fits LogReg and RandomForest inside each outer training fold, reproducing the
  Stage 2 inner 3-fold grid search, then computes SHAP values on the outer test
  rows only.
- Aggregates one-hot SHAP values back to the original feature names and reports
  per-fold importance, rank stability, domain shares and two example patients.

WHY it is structured this way
- No outer test row is used for fitting, tuning, ranking or example selection.
- All preprocessing and model fitting stay inside the sklearn Pipeline.
- The processed CSVs are never edited.
- SHAP explains what the model uses, not what causes CAD.
"""

from __future__ import annotations

import re
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: write PNGs without needing a display

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import yaml
from matplotlib.colors import Normalize
from sklearn.model_selection import (
    GridSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
)

from src.cv import (
    DROP_COLUMNS,
    GROUP_ORDER,
    INNER_SPLITS,
    MODEL_LABELS,
    N_REPEATS,
    N_SPLITS,
    PARAM_GRIDS,
    SEED,
    build_feature_sets,
    build_pipeline,
    effective_feature_count,
)
from src.shared import load_cohorts

ROOT = Path(__file__).resolve().parents[1]
ZAS_PATH = ROOT / "data" / "processed" / "zas_clean.csv"
GROUPS_PATH = ROOT / "configs" / "feature_groups.yaml"
TIERS_PATH = ROOT / "configs" / "tiers.yaml"
OOF_PATH = ROOT / "reports" / "stage5_oof.csv"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
STABILITY_PATH = REPORTS_DIR / "stage5b_shap_stability.csv"
DOMAIN_PATH = REPORTS_DIR / "stage5b_domain_share.csv"
EXAMPLES_PATH = REPORTS_DIR / "shap_examples.csv"
IMPORTANCE_FIGURE = FIGURES_DIR / "shap_importance.png"
STABILITY_FIGURE = FIGURES_DIR / "shap_stability.png"
DOMAIN_FIGURE = FIGURES_DIR / "shap_domain_share.png"

MODEL_ORDER = ("logreg", "random_forest")
MODEL_TITLES = {
    "logreg": "LogisticRegression",
    "random_forest": "RandomForest",
}
SHAP_SCALE = {
    "logreg": "log-odds",
    "random_forest": "probability",
}
DOMAIN_LABELS = {
    "demographics": "Demographics",
    "symptoms_exam": "Symptoms/exam",
    "ecg": "ECG",
    "lab_echo": "Lab/echo",
}
TOP_K = 10
TOP_N_IMPORTANCE = 15
MAX_HEATMAP_ROWS = 20
N_FOLDS = N_SPLITS * N_REPEATS
CI_PERCENTILES = (2.5, 97.5)
ADDITIVITY_TOLERANCE = 1e-6
CLINICAL_EXPECTED = (
    "Age",
    "Typical Chest Pain",
    "EF-TTE",
    "Region RWMA",
    "Tinversion",
    "ESR",
)

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
    }
)


# ---------------------------------------------------------------------------
# SHAP extraction
# ---------------------------------------------------------------------------


def _encoded_feature_mapping(
    prep: object, original_features: list[str]
) -> tuple[list[str], dict[str, str]]:
    """Map every transformed column back to exactly one original feature."""
    encoded_names = [str(name) for name in prep.get_feature_names_out()]
    numeric = [str(column) for column in prep.transformers_[0][2]]
    categorical = [str(column) for column in prep.transformers_[1][2]]

    mapping: dict[str, str] = {}
    for name in encoded_names:
        if name in numeric:
            mapping[name] = name
            continue
        matches = [
            column
            for column in categorical
            if name == column or name.startswith(column + "_")
        ]
        if len(matches) != 1:
            raise RuntimeError(
                f"cannot map transformed feature {name!r} to one original feature: "
                f"{matches}"
            )
        mapping[name] = matches[0]

    mapped = set(mapping.values())
    expected = set(original_features)
    if mapped != expected:
        missing = sorted(expected - mapped)
        extra = sorted(mapped - expected)
        raise RuntimeError(
            f"transformed-feature mapping mismatch: missing={missing}, extra={extra}"
        )
    return encoded_names, mapping


def _positive_class_shap(values: object) -> np.ndarray:
    """Return a 2-D SHAP matrix for the positive class."""
    if isinstance(values, list):
        if len(values) != 2:
            raise RuntimeError(f"expected two class SHAP arrays, got {len(values)}")
        values = values[1]
    array = np.asarray(values, dtype=float)
    if array.ndim == 3:
        if array.shape[2] != 2:
            raise RuntimeError(f"unexpected SHAP shape {array.shape}")
        array = array[:, :, 1]
    if array.ndim != 2:
        raise RuntimeError(f"expected 2-D SHAP values, got shape {array.shape}")
    return array


def _positive_class_base(explainer: object, model_name: str) -> float:
    expected = np.asarray(explainer.expected_value, dtype=float).reshape(-1)
    if model_name == "logreg":
        if expected.size != 1:
            raise RuntimeError(f"unexpected LogReg base value shape {expected.shape}")
        return float(expected[0])
    if expected.size != 2:
        raise RuntimeError(f"unexpected RandomForest base value shape {expected.shape}")
    return float(expected[1])


def _aggregate_to_original(
    shap_matrix: np.ndarray,
    encoded_names: list[str],
    mapping: dict[str, str],
    original_features: list[str],
) -> np.ndarray:
    """Sum one-hot contributions into one column per original feature."""
    if shap_matrix.shape[1] != len(encoded_names):
        raise RuntimeError(
            f"SHAP has {shap_matrix.shape[1]} columns, expected {len(encoded_names)}"
        )
    position = {feature: index for index, feature in enumerate(original_features)}
    aggregated = np.zeros(
        (shap_matrix.shape[0], len(original_features)), dtype=float
    )
    for index, name in enumerate(encoded_names):
        aggregated[:, position[mapping[name]]] += shap_matrix[:, index]
    return aggregated


def _fit_and_explain(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    model_name: str,
    original_features: list[str],
) -> dict:
    """Fit one outer fold and explain its test rows only."""
    pipeline = build_pipeline(model_name, X_train)
    search = GridSearchCV(
        estimator=pipeline,
        param_grid=PARAM_GRIDS[model_name],
        scoring="roc_auc",
        cv=StratifiedKFold(
            n_splits=INNER_SPLITS, shuffle=True, random_state=SEED
        ),
        refit=True,
        n_jobs=1,
        error_score="raise",
    )
    search.fit(X_train, y_train)
    best = search.best_estimator_
    if list(best.classes_) != [0, 1]:
        raise RuntimeError(f"unexpected class order: {list(best.classes_)}")

    prep = best.named_steps["prep"]
    encoded_names, mapping = _encoded_feature_mapping(prep, original_features)
    X_train_transformed = best[:-1].transform(X_train)
    X_test_transformed = best[:-1].transform(X_test)

    if model_name == "logreg":
        masker = shap.maskers.Independent(
            X_train_transformed, max_samples=len(X_train_transformed)
        )
        explainer = shap.LinearExplainer(best.named_steps["model"], masker)
        raw_values = explainer.shap_values(X_test_transformed)
        model_output = best.decision_function(X_test)
    elif model_name == "random_forest":
        explainer = shap.TreeExplainer(best.named_steps["model"])
        raw_values = explainer.shap_values(X_test_transformed)
        model_output = best.predict_proba(X_test)[:, 1]
    else:
        raise ValueError(f"unknown model {model_name!r}")

    shap_matrix = _positive_class_shap(raw_values)
    base_value = _positive_class_base(explainer, model_name)
    aggregated = _aggregate_to_original(
        shap_matrix, encoded_names, mapping, original_features
    )

    gap = np.abs(aggregated.sum(axis=1) + base_value - model_output)
    max_gap = float(gap.max())
    if not np.isfinite(max_gap) or max_gap > ADDITIVITY_TOLERANCE:
        raise RuntimeError(
            f"{model_name}: SHAP additivity failed (max gap {max_gap:.6g})"
        )

    return {
        "aggregated": aggregated,
        "base_value": base_value,
        "model_probability": best.predict_proba(X_test)[:, 1],
        "max_gap": max_gap,
        "best_params": dict(search.best_params_),
        "n_features": len(original_features),
    }


def run_shap_cv(
    X: pd.DataFrame,
    y: pd.Series,
    original_features: list[str],
) -> tuple[
    dict[str, np.ndarray],
    dict[str, pd.DataFrame],
    pd.DataFrame,
]:
    """Run all 25 outer folds for both models and retain row-level SHAP values."""
    outer = RepeatedStratifiedKFold(
        n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED
    )
    splits = list(outer.split(X, y))
    if len(splits) != N_FOLDS:
        raise RuntimeError(f"expected {N_FOLDS} outer folds, got {len(splits)}")

    importance = {
        model: np.zeros((N_FOLDS, len(original_features)), dtype=float)
        for model in MODEL_ORDER
    }
    shap_frames: dict[str, list[pd.DataFrame]] = {
        model: [] for model in MODEL_ORDER
    }
    fold_records: list[dict] = []
    started = time.perf_counter()

    for split_index, (train_index, test_index) in enumerate(splits):
        repeat = split_index // N_SPLITS
        fold = split_index % N_SPLITS
        X_train = X.iloc[train_index]
        y_train = y.iloc[train_index]
        X_test = X.iloc[test_index]

        for model_name in MODEL_ORDER:
            result = _fit_and_explain(
                X_train, y_train, X_test, model_name, original_features
            )
            importance[model_name][split_index] = np.abs(
                result["aggregated"]
            ).mean(axis=0)

            frame = pd.DataFrame(
                result["aggregated"], columns=original_features
            )
            frame.insert(0, "row_id", X.index[test_index].to_numpy())
            frame.insert(1, "repeat", repeat)
            frame.insert(2, "fold", fold)
            frame["base_value"] = result["base_value"]
            frame["model_probability"] = result["model_probability"]
            shap_frames[model_name].append(frame)

            fold_records.append(
                {
                    "split_index": split_index,
                    "repeat": repeat,
                    "fold": fold,
                    "model": model_name,
                    "best_params": result["best_params"],
                    "n_train": int(len(train_index)),
                    "n_test": int(len(test_index)),
                    "max_additivity_gap": result["max_gap"],
                }
            )

        if (split_index + 1) % N_SPLITS == 0:
            print(
                f"[outer] repeat {repeat + 1}/{N_REPEATS} complete "
                f"({time.perf_counter() - started:.1f}s)",
                flush=True,
            )

    combined = {
        model: pd.concat(frames, ignore_index=True)
        for model, frames in shap_frames.items()
    }
    return importance, combined, pd.DataFrame(fold_records)


# ---------------------------------------------------------------------------
# Stability, domain and agreement summaries
# ---------------------------------------------------------------------------


def _rank_folds(importance: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rank features within each fold (1 = largest mean |SHAP|)."""
    n_folds, n_features = importance.shape
    ranks = np.zeros((n_folds, n_features), dtype=float)
    top_k = np.zeros((n_folds, n_features), dtype=bool)
    for index in range(n_folds):
        order = np.argsort(-importance[index], kind="stable")
        ranks[index, order] = np.arange(1, n_features + 1)
        top_k[index, order[:TOP_K]] = True
    return ranks, top_k


def _rank_vector(values: np.ndarray) -> np.ndarray:
    """Rank a single importance vector, 1 = largest."""
    order = np.argsort(-values, kind="stable")
    ranks = np.zeros(len(values), dtype=float)
    ranks[order] = np.arange(1, len(values) + 1)
    return ranks


def _pairwise_spearman(ranks: np.ndarray) -> np.ndarray:
    values: list[float] = []
    for left in range(len(ranks)):
        for right in range(left + 1, len(ranks)):
            first = ranks[left]
            second = ranks[right]
            if np.std(first) == 0 or np.std(second) == 0:
                continue
            values.append(float(np.corrcoef(first, second)[0, 1]))
    return np.asarray(values, dtype=float)


def _pairwise_jaccard(top_k: np.ndarray) -> np.ndarray:
    sets = [set(np.flatnonzero(row)) for row in top_k]
    values: list[float] = []
    for left in range(len(sets)):
        for right in range(left + 1, len(sets)):
            union = sets[left] | sets[right]
            if not union:
                continue
            values.append(len(sets[left] & sets[right]) / len(union))
    return np.asarray(values, dtype=float)


def _sanity_flag(feature: str, values: pd.Series) -> str:
    flags: list[str] = []
    if re.search(
        r"(^|[_\s])(id|index|row|patient|subject|record)([_\s]|$)",
        feature,
        re.IGNORECASE,
    ):
        flags.append("ID-like")
    if values.nunique(dropna=True) <= 1:
        flags.append("constant")
    if values.isna().mean() > 0.5:
        flags.append("mostly missing")
    if feature.strip().lower() in {"target", "lad", "lcx", "rca", "cath"}:
        flags.append("leak-like")
    return "; ".join(flags)


def build_stability_table(
    importance_by_model: dict[str, np.ndarray],
    original_features: list[str],
    feature_to_domain: dict[str, str],
    X: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, dict], dict]:
    """Build per-feature stability summaries and cross-model agreement."""
    frames: list[pd.DataFrame] = []
    details: dict[str, dict] = {}

    for model_name in MODEL_ORDER:
        importance = importance_by_model[model_name]
        ranks, top_k = _rank_folds(importance)
        spearman = _pairwise_spearman(ranks)
        jaccard = _pairwise_jaccard(top_k)
        mean_abs = importance.mean(axis=0)
        ci_low, ci_high = np.percentile(
            importance, CI_PERCENTILES, axis=0
        )
        mean_rank = ranks.mean(axis=0)
        overall_rank = _rank_vector(mean_abs)
        top10_count = top_k.sum(axis=0)

        records = []
        for index, feature in enumerate(original_features):
            records.append(
                {
                    "model": model_name,
                    "model_label": MODEL_LABELS[model_name],
                    "feature": feature,
                    "domain": feature_to_domain[feature],
                    "domain_label": DOMAIN_LABELS[
                        feature_to_domain[feature]
                    ],
                    "mean_abs_shap": float(mean_abs[index]),
                    "ci_low": float(ci_low[index]),
                    "ci_high": float(ci_high[index]),
                    "fold_min": float(importance[:, index].min()),
                    "fold_max": float(importance[:, index].max()),
                    "mean_rank": float(mean_rank[index]),
                    "rank_overall": int(overall_rank[index]),
                    "top10_count": int(top10_count[index]),
                    "top10_frequency": float(
                        top10_count[index] / N_FOLDS
                    ),
                    "n_folds": N_FOLDS,
                    "n_unique": int(X[feature].nunique(dropna=True)),
                    "missing_rate": float(X[feature].isna().mean()),
                    "sanity_flag": _sanity_flag(feature, X[feature]),
                    "shap_scale": SHAP_SCALE[model_name],
                    "pairwise_spearman_mean": float(
                        np.mean(spearman)
                    ),
                    "pairwise_spearman_min": float(np.min(spearman)),
                    "pairwise_spearman_max": float(np.max(spearman)),
                    "top10_jaccard_mean": float(np.mean(jaccard)),
                    "top10_jaccard_min": float(np.min(jaccard)),
                    "top10_jaccard_max": float(np.max(jaccard)),
                }
            )
        frame = pd.DataFrame(records)
        frames.append(frame)
        details[model_name] = {
            "importance": importance,
            "ranks": ranks,
            "top_k": top_k,
            "spearman": spearman,
            "jaccard": jaccard,
            "mean_abs": mean_abs,
            "overall_rank": overall_rank,
            "top10_count": top10_count,
        }

    table = pd.concat(frames, ignore_index=True)
    table["model_order"] = table["model"].map(
        {model: index for index, model in enumerate(MODEL_ORDER)}
    )
    table = table.sort_values(
        ["model_order", "rank_overall"]
    ).reset_index(drop=True)
    table = table.drop(columns=["model_order"])

    overall = {
        model: importance_by_model[model].mean(axis=0)
        for model in MODEL_ORDER
    }
    overall_ranks = {
        model: _rank_vector(values) for model, values in overall.items()
    }
    cross_spearman = float(
        np.corrcoef(
            overall_ranks["logreg"], overall_ranks["random_forest"]
        )[0, 1]
    )
    top_sets = {
        model: set(
            np.flatnonzero(overall_ranks[model] <= TOP_K).tolist()
        )
        for model in MODEL_ORDER
    }
    cross_jaccard = len(
        top_sets["logreg"] & top_sets["random_forest"]
    ) / len(top_sets["logreg"] | top_sets["random_forest"])

    comparison_n = min(TOP_K, len(original_features))
    comparison_rows = []
    logreg_order = np.argsort(-overall["logreg"], kind="stable")[
        :comparison_n
    ]
    forest_order = np.argsort(
        -overall["random_forest"], kind="stable"
    )[:comparison_n]
    for position in range(comparison_n):
        logreg_index = int(logreg_order[position])
        forest_index = int(forest_order[position])
        comparison_rows.append(
            {
                "rank": position + 1,
                "logreg_feature": original_features[logreg_index],
                "logreg_domain": DOMAIN_LABELS[
                    feature_to_domain[original_features[logreg_index]]
                ],
                "logreg_mean_abs_shap": float(
                    overall["logreg"][logreg_index]
                ),
                "random_forest_feature": original_features[forest_index],
                "random_forest_domain": DOMAIN_LABELS[
                    feature_to_domain[original_features[forest_index]]
                ],
                "random_forest_mean_abs_shap": float(
                    overall["random_forest"][forest_index]
                ),
            }
        )

    agreement = {
        "spearman": cross_spearman,
        "top10_jaccard": float(cross_jaccard),
        "overall": overall,
        "overall_ranks": overall_ranks,
        "top_sets": top_sets,
        "comparison": pd.DataFrame(comparison_rows),
    }
    table["cross_model_spearman"] = cross_spearman
    table["cross_model_top10_jaccard"] = float(cross_jaccard)
    return table, details, agreement


def build_domain_shares(
    importance_by_model: dict[str, np.ndarray],
    original_features: list[str],
    feature_to_domain: dict[str, str],
) -> pd.DataFrame:
    records: list[dict] = []
    indices_by_domain = {
        domain: [
            index
            for index, feature in enumerate(original_features)
            if feature_to_domain[feature] == domain
        ]
        for domain in GROUP_ORDER
    }
    for model_name in MODEL_ORDER:
        importance = importance_by_model[model_name]
        shares = []
        for fold_index in range(N_FOLDS):
            total = float(importance[fold_index].sum())
            if total <= 0:
                raise RuntimeError(
                    f"{model_name}: total mean |SHAP| is not positive in fold {fold_index}"
                )
            row = {}
            for domain in GROUP_ORDER:
                row[domain] = float(
                    importance[fold_index, indices_by_domain[domain]].sum()
                    / total
                )
            shares.append(row)
        share_frame = pd.DataFrame(shares)
        for domain in GROUP_ORDER:
            values = share_frame[domain].to_numpy(dtype=float)
            low, high = np.percentile(values, CI_PERCENTILES)
            records.append(
                {
                    "model": model_name,
                    "model_label": MODEL_LABELS[model_name],
                    "domain": domain,
                    "domain_label": DOMAIN_LABELS[domain],
                    "n_features": int(len(indices_by_domain[domain])),
                    "mean_share": float(values.mean()),
                    "ci_low": float(low),
                    "ci_high": float(high),
                    "fold_min": float(values.min()),
                    "fold_max": float(values.max()),
                    "n_folds": N_FOLDS,
                }
            )
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Example patients
# ---------------------------------------------------------------------------


def build_examples(
    shap_frames: dict[str, pd.DataFrame],
    oof: pd.DataFrame,
    tiers: dict,
    original_features: list[str],
    feature_to_domain: dict[str, str],
) -> tuple[pd.DataFrame, list[dict]]:
    """Select one clear High-tier patient and one {both} patient from repeat 0."""
    repeat_zero = oof[oof["repeat"] == 0].copy()
    if len(repeat_zero) != len(oof[oof["repeat"] == 0]["row_id"].unique()):
        raise RuntimeError("repeat 0 does not have one row per patient")

    high = repeat_zero[
        (repeat_zero["p_calibrated"] >= tiers["high_cutoff"])
        & (repeat_zero["prediction_set"] == "CAD")
    ].sort_values(["p_calibrated", "row_id"], ascending=[False, True])
    if high.empty:
        high = repeat_zero[
            (repeat_zero["p_calibrated"] >= tiers["high_cutoff"])
            & (~repeat_zero["uncertain"])
        ].sort_values(["p_calibrated", "row_id"], ascending=[False, True])
    if high.empty:
        raise RuntimeError("no High-tier example patient found")

    both = repeat_zero[repeat_zero["prediction_set"] == "both"].copy()
    if both.empty:
        raise RuntimeError("no {both} example patient found")
    both["distance_to_half"] = (both["p_calibrated"] - 0.5).abs()
    both = both.sort_values(["distance_to_half", "row_id"])

    selected = [
        ("high_tier", high.iloc[0]),
        ("both", both.iloc[0]),
    ]
    records: list[dict] = []
    selected_meta: list[dict] = []
    for example_type, meta in selected:
        row_id = int(meta["row_id"])
        fold = int(meta["fold"])
        selected_meta.append(
            {
                "example_type": example_type,
                "row_id": row_id,
                "fold": fold,
                "p_calibrated": float(meta["p_calibrated"]),
                "p_uncalibrated": float(meta["p_uncalibrated"]),
                "prediction_set": str(meta["prediction_set"]),
            }
        )
        for model_name in MODEL_ORDER:
            frame = shap_frames[model_name]
            match = frame[
                (frame["repeat"] == 0) & (frame["row_id"] == row_id)
            ]
            if len(match) != 1:
                raise RuntimeError(
                    f"{model_name}: expected one SHAP row for row_id={row_id}, "
                    f"found {len(match)}"
                )
            shap_row = match.iloc[0]
            feature_rows = []
            for feature in original_features:
                value = float(shap_row[feature])
                feature_rows.append(
                    {
                        "example_type": example_type,
                        "row_id": row_id,
                        "repeat": 0,
                        "fold": fold,
                        "model": model_name,
                        "model_label": MODEL_LABELS[model_name],
                        "feature": feature,
                        "domain": feature_to_domain[feature],
                        "domain_label": DOMAIN_LABELS[
                            feature_to_domain[feature]
                        ],
                        "shap_value": value,
                        "abs_shap": abs(value),
                        "shap_scale": SHAP_SCALE[model_name],
                        "base_value": float(shap_row["base_value"]),
                        "model_probability": float(
                            shap_row["model_probability"]
                        ),
                        "stage5a_p_calibrated": float(
                            meta["p_calibrated"]
                        ),
                        "stage5a_p_uncalibrated": float(
                            meta["p_uncalibrated"]
                        ),
                        "stage5a_prediction_set": str(
                            meta["prediction_set"]
                        ),
                    }
                )
            ranked = pd.DataFrame(feature_rows).sort_values(
                ["abs_shap", "feature"],
                ascending=[False, True],
            )
            ranked = ranked.head(8).reset_index(drop=True)
            ranked["rank"] = np.arange(1, len(ranked) + 1)
            records.extend(ranked.to_dict("records"))

    examples = pd.DataFrame(records)
    examples["model_order"] = examples["model"].map(
        {model: index for index, model in enumerate(MODEL_ORDER)}
    )
    examples["example_order"] = examples["example_type"].map(
        {"high_tier": 0, "both": 1}
    )
    examples = examples.sort_values(
        ["example_order", "model_order", "rank"]
    ).reset_index(drop=True)
    examples = examples.drop(columns=["model_order", "example_order"])
    return examples, selected_meta


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def plot_importance(
    table: pd.DataFrame, details: dict[str, dict], path: Path
) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(12.2, 6.3))
    colors = {"logreg": "#4C72B0", "random_forest": "#55A868"}

    for axis, model_name in zip(axes, MODEL_ORDER):
        subset = (
            table[table["model"] == model_name]
            .sort_values("rank_overall")
            .head(TOP_N_IMPORTANCE)
            .sort_values("rank_overall", ascending=False)
        )
        values = subset["mean_abs_shap"].to_numpy(dtype=float)
        lower = np.maximum(
            values - subset["ci_low"].to_numpy(dtype=float), 0.0
        )
        upper = np.maximum(
            subset["ci_high"].to_numpy(dtype=float) - values, 0.0
        )
        positions = np.arange(len(subset))
        axis.barh(
            positions,
            values,
            color=colors[model_name],
            xerr=np.vstack([lower, upper]),
            capsize=3,
            error_kw={"elinewidth": 1.0, "ecolor": "#333333"},
        )
        for position, value, high in zip(
            positions, values, subset["ci_high"].to_numpy(dtype=float)
        ):
            axis.text(
                max(value, high) + max(values.max() * 0.015, 0.002),
                position,
                f"{value:.3f}",
                va="center",
                fontsize=7.5,
            )
        axis.set_yticks(positions)
        axis.set_yticklabels(subset["feature"], fontsize=8)
        axis.set_xlabel(f"Mean |SHAP| ({SHAP_SCALE[model_name]})")
        axis.set_title(
            f"{MODEL_TITLES[model_name]} - top {TOP_N_IMPORTANCE} features"
        )
        axis.grid(axis="x", alpha=0.25)
        axis.set_xlim(0, max(subset["ci_high"].max() * 1.22, 0.01))

    figure.suptitle(
        "SHAP importance across 25 outer folds (mean and 95% fold interval)",
        fontsize=10,
    )
    figure.text(
        0.01,
        0.01,
        "Bars: mean of the 25 fold-level mean |SHAP| values. Error bars: "
        "2.5-97.5 percentiles across folds. LogReg is in log-odds; RandomForest "
        "is in probability.",
        fontsize=8,
        color="#555555",
    )
    figure.tight_layout(rect=(0, 0.04, 1, 0.95))
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=170)
    plt.close(figure)


def plot_stability(
    table: pd.DataFrame,
    details: dict[str, dict],
    original_features: list[str],
    path: Path,
) -> None:
    figure = plt.figure(figsize=(13.0, 10.5))
    grid = figure.add_gridspec(
        2,
        3,
        width_ratios=[5.0, 1.1, 0.18],
        hspace=0.42,
        wspace=0.06,
    )
    cmap = plt.get_cmap("viridis_r").copy()
    cmap.set_bad("#f0f0f0")
    norm = Normalize(vmin=1, vmax=TOP_K)

    for row_index, model_name in enumerate(MODEL_ORDER):
        subset = (
            table[(table["model"] == model_name) & (table["top10_count"] > 0)]
            .sort_values(
                ["top10_count", "mean_abs_shap", "rank_overall"],
                ascending=[False, False, True],
            )
            .head(MAX_HEATMAP_ROWS)
            .reset_index(drop=True)
        )
        if subset.empty:
            raise RuntimeError(f"{model_name}: no feature entered the top 10")

        positions = {
            feature: index
            for index, feature in enumerate(subset["feature"])
        }
        matrix = np.full((len(subset), N_FOLDS), np.nan, dtype=float)
        for fold_index in range(N_FOLDS):
            for feature_index, feature in enumerate(original_features):
                rank = details[model_name]["ranks"][fold_index, feature_index]
                if rank <= TOP_K and feature in positions:
                    matrix[positions[feature], fold_index] = rank

        heat_axis = figure.add_subplot(grid[row_index, 0])
        frequency_axis = figure.add_subplot(
            grid[row_index, 1], sharey=heat_axis
        )
        color_axis = figure.add_subplot(grid[row_index, 2])

        masked = np.ma.masked_invalid(matrix)
        image = heat_axis.imshow(
            masked,
            aspect="auto",
            cmap=cmap,
            norm=norm,
            interpolation="nearest",
        )
        heat_axis.set_xticks(np.arange(N_FOLDS))
        heat_axis.set_xticklabels(
            [
                f"R{repeat + 1}F{fold + 1}"
                for repeat in range(N_REPEATS)
                for fold in range(N_SPLITS)
            ],
            rotation=90,
            fontsize=6.5,
        )
        for boundary in (4.5, 9.5, 14.5, 19.5):
            heat_axis.axvline(boundary, color="white", linewidth=1.0)
        heat_axis.set_yticks(np.arange(len(subset)))
        heat_axis.set_yticklabels(subset["feature"], fontsize=7.5)
        heat_axis.set_title(
            f"{MODEL_TITLES[model_name]} - top-10 rank by fold"
        )
        heat_axis.set_xlabel("Outer fold (repeat/fold)")

        frequency_axis.barh(
            np.arange(len(subset)),
            subset["top10_count"].to_numpy(dtype=float),
            color="#DD8452",
            height=0.7,
        )
        frequency_axis.set_xlim(0, N_FOLDS)
        frequency_axis.set_xticks([0, 5, 10, 15, 20, 25])
        frequency_axis.set_xlabel("Top-10 folds")
        frequency_axis.grid(axis="x", alpha=0.25)
        frequency_axis.tick_params(axis="y", left=False, labelleft=False)

        colorbar = figure.colorbar(
            image, cax=color_axis, ticks=[1, 5, 10]
        )
        colorbar.set_label("Rank", fontsize=8)
        colorbar.ax.tick_params(labelsize=7)

    figure.suptitle(
        "SHAP rank-frequency stability: top-10 membership across 25 folds",
        fontsize=10,
    )
    figure.text(
        0.01,
        0.01,
        "Colour = rank within that fold (1 = largest mean |SHAP|); blank = "
        "outside the top 10. Rows are the most frequent top-10 features "
        f"(up to {MAX_HEATMAP_ROWS} per model).",
        fontsize=8,
        color="#555555",
    )
    figure.subplots_adjust(
        left=0.20, right=0.95, top=0.93, bottom=0.08
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=170)
    plt.close(figure)


def plot_domain_shares(domain: pd.DataFrame, path: Path) -> None:
    figure, axis = plt.subplots(figsize=(8.8, 5.3))
    colors = {"logreg": "#4C72B0", "random_forest": "#55A868"}
    y = np.arange(len(GROUP_ORDER))
    width = 0.36
    label_pad = max(float(domain["ci_high"].max()) * 0.02, 0.004)

    for offset, model_name in zip((-width / 2, width / 2), MODEL_ORDER):
        subset = domain[domain["model"] == model_name].set_index("domain")
        values = np.array(
            [subset.loc[domain_name, "mean_share"] for domain_name in GROUP_ORDER],
            dtype=float,
        )
        lower = np.array(
            [
                values[index]
                - subset.loc[domain_name, "ci_low"]
                for index, domain_name in enumerate(GROUP_ORDER)
            ],
            dtype=float,
        )
        upper = np.array(
            [
                subset.loc[domain_name, "ci_high"] - values[index]
                for index, domain_name in enumerate(GROUP_ORDER)
            ],
            dtype=float,
        )
        bars = axis.barh(
            y + offset,
            values,
            height=width,
            color=colors[model_name],
            label=MODEL_TITLES[model_name],
            xerr=np.vstack([np.maximum(lower, 0), np.maximum(upper, 0)]),
            capsize=3,
            error_kw={"elinewidth": 1.0, "ecolor": "#333333"},
        )
        for index, (bar, value) in enumerate(zip(bars, values)):
            high = float(subset.loc[GROUP_ORDER[index], "ci_high"])
            axis.text(
                max(value, high) + label_pad,
                bar.get_y() + bar.get_height() / 2,
                f"{value:.1%}",
                va="center",
                fontsize=8,
            )

    axis.set_yticks(y)
    axis.set_yticklabels(
        [DOMAIN_LABELS[domain_name] for domain_name in GROUP_ORDER]
    )
    axis.invert_yaxis()
    axis.set_xlabel("Share of total mean |SHAP|")
    axis.set_title("Domain share of SHAP attribution")
    axis.set_xlim(0, max(domain["ci_high"].max() * 1.30, 0.05))
    axis.grid(axis="x", alpha=0.25)
    axis.legend(frameon=False, loc="lower right")
    figure.text(
        0.01,
        0.01,
        "Shares are computed within each fold, then averaged across the 25 "
        "folds. Error bars: 2.5-97.5 percentiles across folds.",
        fontsize=8,
        color="#555555",
    )
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=170)
    plt.close(figure)


# ---------------------------------------------------------------------------
# Printing
# ---------------------------------------------------------------------------


def _header(title: str) -> None:
    print("\n" + "=" * 112)
    print(title)
    print("=" * 112)


def print_stability(
    table: pd.DataFrame, details: dict[str, dict]
) -> None:
    _header("SHAP stability across the 25 outer folds")
    for model_name in MODEL_ORDER:
        detail = details[model_name]
        print(
            f"\n{MODEL_TITLES[model_name]} ({SHAP_SCALE[model_name]} SHAP)"
        )
        print(
            f"  Pairwise Spearman: mean {np.mean(detail['spearman']):.3f} "
            f"[min {np.min(detail['spearman']):.3f}, "
            f"max {np.max(detail['spearman']):.3f}]"
        )
        print(
            f"  Top-10 Jaccard:    mean {np.mean(detail['jaccard']):.3f} "
            f"[min {np.min(detail['jaccard']):.3f}, "
            f"max {np.max(detail['jaccard']):.3f}]"
        )
        top = (
            table[table["model"] == model_name]
            .sort_values("rank_overall")
            .head(TOP_N_IMPORTANCE)
            .copy()
        )
        top["95% interval"] = top.apply(
            lambda row: f"[{row['ci_low']:.3f}, {row['ci_high']:.3f}]",
            axis=1,
        )
        display = top[
            [
                "rank_overall",
                "feature",
                "domain_label",
                "mean_abs_shap",
                "95% interval",
                "top10_count",
            ]
        ].copy()
        display.columns = [
            "rank",
            "feature",
            "domain",
            "mean |SHAP|",
            "95% interval",
            "top-10 folds",
        ]
        display["top-10 folds"] = display["top-10 folds"].astype(int)
        print("\n  Top features by overall mean |SHAP|:")
        print(
            display.to_string(
                index=False, float_format=lambda value: f"{value:.3f}"
            )
        )

        frequent = (
            table[table["model"] == model_name]
            .sort_values(
                ["top10_count", "mean_abs_shap"],
                ascending=[False, False],
            )
            .head(TOP_K)
            .copy()
        )
        frequent = frequent[
            ["feature", "domain_label", "top10_count", "mean_abs_shap"]
        ]
        frequent.columns = [
            "feature",
            "domain",
            "top-10 folds",
            "mean |SHAP|",
        ]
        frequent["top-10 folds"] = frequent["top-10 folds"].astype(int)
        print("\n  Most frequent top-10 features:")
        print(
            frequent.to_string(
                index=False, float_format=lambda value: f"{value:.3f}"
            )
        )


def print_domains(domain: pd.DataFrame) -> None:
    _header("Domain share of total mean |SHAP|")
    display = domain[
        [
            "model",
            "domain_label",
            "n_features",
            "mean_share",
            "ci_low",
            "ci_high",
        ]
    ].copy()
    display["model"] = display["model"].map(MODEL_LABELS)
    display["95% interval"] = display.apply(
        lambda row: f"[{row['ci_low']:.3f}, {row['ci_high']:.3f}]",
        axis=1,
    )
    display = display.drop(columns=["ci_low", "ci_high"])
    display.columns = [
        "model",
        "domain",
        "n features",
        "mean share",
        "95% interval",
    ]
    print(
        display.to_string(
            index=False, float_format=lambda value: f"{value:.3f}"
        )
    )
    print(
        "\nShares sum to 1 within each model and fold. They describe "
        "attribution, not ablation gain or causal effect."
    )


def print_agreement(agreement: dict) -> None:
    _header("Agreement between LogReg and RandomForest")
    print(
        f"Spearman correlation between overall feature rankings: "
        f"{agreement['spearman']:.3f}"
    )
    print(
        f"Top-10 Jaccard overlap between the two overall top-10 sets: "
        f"{agreement['top10_jaccard']:.3f}"
    )
    display = agreement["comparison"].copy()
    display.columns = [
        "rank",
        "LogReg feature",
        "LogReg domain",
        "LogReg mean |SHAP|",
        "RandomForest feature",
        "RandomForest domain",
        "RandomForest mean |SHAP|",
    ]
    print("\nTop-10 side by side:")
    print(
        display.to_string(
            index=False, float_format=lambda value: f"{value:.3f}"
        )
    )


def print_examples(
    examples: pd.DataFrame, selected_meta: list[dict]
) -> None:
    _header("Example patients (repeat 0)")
    for meta in selected_meta:
        print(
            f"{meta['example_type']}: row_id={meta['row_id']}, "
            f"fold={meta['fold']}, "
            f"calibrated p={meta['p_calibrated']:.3f}, "
            f"set={meta['prediction_set']}"
        )
    display = examples[
        [
            "example_type",
            "row_id",
            "model_label",
            "rank",
            "feature",
            "domain_label",
            "shap_value",
            "abs_shap",
            "shap_scale",
        ]
    ].copy()
    display.columns = [
        "example",
        "row_id",
        "model",
        "rank",
        "feature",
        "domain",
        "SHAP",
        "|SHAP|",
        "scale",
    ]
    print("\nTop-8 contributions per patient and model:")
    print(
        display.to_string(
            index=False, float_format=lambda value: f"{value:.3f}"
        )
    )


def print_sanity(table: pd.DataFrame) -> None:
    _header("Sanity check: are the top features clinically plausible?")
    for model_name in MODEL_ORDER:
        top = (
            table[table["model"] == model_name]
            .sort_values("rank_overall")
            .head(TOP_K)
            .copy()
        )
        display = top[
            [
                "rank_overall",
                "feature",
                "domain_label",
                "mean_abs_shap",
                "top10_count",
                "sanity_flag",
            ]
        ].copy()
        display.columns = [
            "rank",
            "feature",
            "domain",
            "mean |SHAP|",
            "top-10 folds",
            "flag",
        ]
        display["top-10 folds"] = display["top-10 folds"].astype(int)
        display["flag"] = display["flag"].replace("", "-")
        print(f"\n{MODEL_TITLES[model_name]} top-10:")
        print(
            display.to_string(
                index=False, float_format=lambda value: f"{value:.3f}"
            )
        )

        present = [
            feature
            for feature in CLINICAL_EXPECTED
            if feature in set(top["feature"])
        ]
        print(
            "  Example clinically expected features present: "
            + (", ".join(present) if present else "none")
        )
        flagged = top[top["sanity_flag"] != ""]
        if flagged.empty:
            print(
                "  No ID-like, constant, mostly-missing or leak-like "
                "feature is in the top 10."
            )
        else:
            print("  Flagged top-10 features:")
            print(
                flagged[["feature", "sanity_flag"]].to_string(index=False)
            )

    all_flags = (
        table[table["sanity_flag"] != ""]
        .drop_duplicates("feature")[["feature", "sanity_flag"]]
        .sort_values("feature")
    )
    if all_flags.empty:
        print(
            "\nAcross all 54 effective features, no ID-like, constant, "
            "mostly-missing or leak-like column was found. Exertional CP is "
            "excluded by design because it is constant."
        )
    else:
        print("\nFeatures with a non-empty sanity flag (all ranks):")
        print(all_flags.to_string(index=False))


def print_summary(
    table: pd.DataFrame,
    details: dict[str, dict],
    domain: pd.DataFrame,
    agreement: dict,
    selected_meta: list[dict],
) -> None:
    logreg_top = (
        table[table["model"] == "logreg"]
        .sort_values("rank_overall")
        .head(TOP_K)["feature"]
        .tolist()
    )
    forest_top = (
        table[table["model"] == "random_forest"]
        .sort_values("rank_overall")
        .head(TOP_K)["feature"]
        .tolist()
    )
    logreg_present = [
        feature for feature in CLINICAL_EXPECTED if feature in logreg_top
    ]
    forest_present = [
        feature for feature in CLINICAL_EXPECTED if feature in forest_top
    ]
    flagged_top = table[
        (table["rank_overall"] <= TOP_K) & (table["sanity_flag"] != "")
    ]
    if flagged_top.empty:
        flag_text = "no ID-like or constant column is near the top"
    else:
        flag_text = (
            "flagged near the top: "
            + "; ".join(
                f"{row['feature']} ({row['sanity_flag']})"
                for _, row in flagged_top.iterrows()
            )
        )

    logreg_detail = details["logreg"]
    forest_detail = details["random_forest"]
    logreg_domain = domain[domain["model"] == "logreg"].set_index("domain")
    forest_domain = domain[
        domain["model"] == "random_forest"
    ].set_index("domain")
    dominant_logreg = max(
        GROUP_ORDER, key=lambda name: logreg_domain.loc[name, "mean_share"]
    )
    dominant_forest = max(
        GROUP_ORDER, key=lambda name: forest_domain.loc[name, "mean_share"]
    )
    shared_features = [
        feature for feature in logreg_top if feature in forest_top
    ]
    shared_text = (
        ", ".join(shared_features)
        if shared_features
        else "no overlapping top-10 feature"
    )

    _header("5-line plain-English summary")
    print(
        f"1. Top-10 lists: LogReg leads with "
        f"{', '.join(logreg_top[:4])}; RandomForest leads with "
        f"{', '.join(forest_top[:4])}; "
        f"{len(logreg_present)}/6 and {len(forest_present)}/6 of the named "
        f"clinical examples appear, and {flag_text}."
    )
    print(
        f"2. LogReg rankings have mean pairwise Spearman "
        f"{np.mean(logreg_detail['spearman']):.3f} "
        f"(min {np.min(logreg_detail['spearman']):.3f}, "
        f"max {np.max(logreg_detail['spearman']):.3f}) and mean top-10 "
        f"Jaccard {np.mean(logreg_detail['jaccard']):.3f}; RandomForest has "
        f"Spearman {np.mean(forest_detail['spearman']):.3f} "
        f"(min {np.min(forest_detail['spearman']):.3f}, "
        f"max {np.max(forest_detail['spearman']):.3f}) and Jaccard "
        f"{np.mean(forest_detail['jaccard']):.3f}."
    )
    print(
        f"3. The largest SHAP share is {DOMAIN_LABELS[dominant_logreg]} "
        f"({logreg_domain.loc[dominant_logreg, 'mean_share']:.1%}) for LogReg "
        f"and {DOMAIN_LABELS[dominant_forest]} "
        f"({forest_domain.loc[dominant_forest, 'mean_share']:.1%}) for "
        f"RandomForest; these are attribution shares, not ablation gains."
    )
    print(
        f"4. Cross-model agreement is Spearman "
        f"{agreement['spearman']:.3f} with top-10 Jaccard "
        f"{agreement['top10_jaccard']:.3f}; the models share "
        f"{len(shared_features)} top-10 features ({shared_text})."
    )
    print(
        f"5. SHAP shows what the model uses, not what causes CAD; the 25 folds "
        f"are correlated, intervals are descriptive, and example row ids "
        f"{selected_meta[0]['row_id']} and {selected_meta[1]['row_id']} are "
        f"illustrations only. External validation is still required."
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    started = time.perf_counter()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("Stage 5b - SHAP explanations and stability")
    print(
        f"Seed: {SEED}; outer CV: {N_SPLITS}-fold x {N_REPEATS} repeats; "
        f"inner {INNER_SPLITS}-fold GridSearchCV"
    )
    print(f"Data: {ZAS_PATH.relative_to(ROOT)}; shap {shap.__version__}\n")

    zas, _ = load_cohorts()
    y = zas["target"].astype(int).reset_index(drop=True)
    X_all = zas.drop(columns=["target"]).reset_index(drop=True)
    if not X_all.index.equals(pd.RangeIndex(len(X_all))):
        raise RuntimeError("ZAS index is not 0..n-1")

    groups = yaml.safe_load(GROUPS_PATH.read_text(encoding="utf-8"))
    feature_sets = build_feature_sets(groups, list(X_all.columns))
    columns = feature_sets["D_all"]
    X = X_all[columns]
    original_features = [
        column for column in columns if column not in DROP_COLUMNS
    ]
    if len(original_features) != effective_feature_count(columns):
        raise RuntimeError("effective feature count mismatch")

    feature_to_domain: dict[str, str] = {}
    for domain in GROUP_ORDER:
        for feature in groups[domain]:
            feature_to_domain[feature] = domain
    missing = sorted(
        set(original_features) - set(feature_to_domain)
    )
    if missing:
        raise RuntimeError(f"features missing a domain: {missing}")

    print(
        f"Set D: {len(columns)} raw features, {len(original_features)} "
        f"effective after dropping {', '.join(DROP_COLUMNS)}; "
        f"n={len(X)}, CAD={int(y.sum())}, normal={int((y == 0).sum())}"
    )
    for domain in GROUP_ORDER:
        count = sum(
            1
            for feature in original_features
            if feature_to_domain[feature] == domain
        )
        print(f"  {DOMAIN_LABELS[domain]:<15} {count:2d} features")

    importance, shap_frames, fold_table = run_shap_cv(
        X, y, original_features
    )
    gaps = fold_table["max_additivity_gap"].to_numpy(dtype=float)
    print(
        f"[check] SHAP additivity OK for all {len(fold_table)} folds "
        f"(max gap {gaps.max():.2e})"
    )
    print(
        f"[check] explained {sum(len(frame) for frame in shap_frames.values())} "
        f"outer-test rows across {len(fold_table)} fold-model fits"
    )

    table, details, agreement = build_stability_table(
        importance, original_features, feature_to_domain, X
    )
    table.to_csv(STABILITY_PATH, index=False, float_format="%.6f")
    print(f"\n[saved] {STABILITY_PATH.relative_to(ROOT)} ({len(table)} rows)")

    domain = build_domain_shares(
        importance, original_features, feature_to_domain
    )
    domain.to_csv(DOMAIN_PATH, index=False, float_format="%.6f")
    print(f"[saved] {DOMAIN_PATH.relative_to(ROOT)} ({len(domain)} rows)")

    tiers = yaml.safe_load(TIERS_PATH.read_text(encoding="utf-8"))
    oof = pd.read_csv(OOF_PATH)
    examples, selected_meta = build_examples(
        shap_frames, oof, tiers, original_features, feature_to_domain
    )
    examples.to_csv(EXAMPLES_PATH, index=False, float_format="%.6f")
    print(
        f"[saved] {EXAMPLES_PATH.relative_to(ROOT)} ({len(examples)} rows)"
    )

    plot_importance(table, details, IMPORTANCE_FIGURE)
    print(f"[saved] {IMPORTANCE_FIGURE.relative_to(ROOT)}")
    plot_stability(
        table, details, original_features, STABILITY_FIGURE
    )
    print(f"[saved] {STABILITY_FIGURE.relative_to(ROOT)}")
    plot_domain_shares(domain, DOMAIN_FIGURE)
    print(f"[saved] {DOMAIN_FIGURE.relative_to(ROOT)}")

    print_stability(table, details)
    print_domains(domain)
    print_agreement(agreement)
    print_examples(examples, selected_meta)
    print_sanity(table)
    print_summary(table, details, domain, agreement, selected_meta)

    print(f"\nTotal runtime: {time.perf_counter() - started:.1f}s")


if __name__ == "__main__":
    main()
