"""Stage 3: leakage audit on Z-Alizadeh Sani, feature set D.

WHY this file exists:
- Stage 2 measured honest nested-CV performance. Stage 3 deliberately runs the
  two common mistakes (SMOTE before splitting, feature selection on all labels)
  to quantify how much they inflate reported scores.
- Only CORRECT and SMOTE_IN_FOLDS are valid estimates. The three WRONG_*
  variants are labelled loudly in code and in every output row.
- CORRECT is not refitted: it is loaded from Stage 2's set-D out-of-fold file.

Reads ONLY data/processed/zas_clean.csv and Stage 2's OOF predictions.
"""

from __future__ import annotations

import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless plotting

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from matplotlib.patches import Patch
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.cv import (
    DROP_COLUMNS,
    INNER_SPLITS,
    MODEL_LABELS,
    MODEL_NAMES,
    N_REPEATS,
    N_SPLITS,
    PARAM_GRIDS,
    SEED,
    ColumnDropper,
    SexTypoFixer,
    build_feature_sets,
    build_preprocessor,
    effective_feature_count,
    make_estimator,
    split_feature_types,
)
from src.stage2 import compute_metrics

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "zas_clean.csv"
GROUPS_PATH = ROOT / "configs" / "feature_groups.yaml"
STAGE2_RESULTS_PATH = ROOT / "reports" / "stage2_results.csv"
STAGE2_OOF_PATH = ROOT / "reports" / "oof_predictions.csv"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
RESULTS_PATH = REPORTS_DIR / "stage3_results.csv"
INFLATION_PATH = REPORTS_DIR / "stage3_inflation.csv"
OOF_PATH = REPORTS_DIR / "stage3_oof_predictions.csv"
FIGURE_PATH = FIGURES_DIR / "leakage_inflation.png"

N_BOOTSTRAP = 1000
THRESHOLD = 0.5
METRICS = ("roc_auc", "accuracy", "recall", "f1")
METRIC_LABELS = {
    "roc_auc": "ROC-AUC",
    "accuracy": "Accuracy",
    "recall": "Recall",
    "f1": "F1",
}
VARIANTS = (
    "CORRECT",
    "SMOTE_IN_FOLDS",
    "WRONG_SMOTE_FIRST",
    "WRONG_SELECT_FIRST",
    "WRONG_BOTH",
)
WRONG_VARIANTS = ("WRONG_SMOTE_FIRST", "WRONG_SELECT_FIRST", "WRONG_BOTH")
LEAKY = {
    "CORRECT": False,
    "SMOTE_IN_FOLDS": False,
    "WRONG_SMOTE_FIRST": True,
    "WRONG_SELECT_FIRST": True,
    "WRONG_BOTH": True,
}
VARIANT_LABELS = {
    "CORRECT": "CORRECT\n(Stage 2 OOF)",
    "SMOTE_IN_FOLDS": "SMOTE\nin folds (valid)",
    "WRONG_SMOTE_FIRST": "SMOTE first\n(WRONG)",
    "WRONG_SELECT_FIRST": "Select first\n(WRONG)",
    "WRONG_BOTH": "Both\n(WRONG)",
}
VARIANT_COLORS = {
    "CORRECT": "#1B5E20",
    "SMOTE_IN_FOLDS": "#66BB6A",
    "WRONG_SMOTE_FIRST": "#C62828",
    "WRONG_SELECT_FIRST": "#EF6C00",
    "WRONG_BOTH": "#8E0000",
}
PIPELINE_ORDERS = {
    "CORRECT": (
        "outer split -> in-fold impute/encode/scale -> inner GridSearchCV -> "
        "fit -> predict untouched test (loaded from Stage 2 set-D OOF)"
    ),
    "SMOTE_IN_FOLDS": (
        "outer split -> [impute -> encode -> scale -> SMOTE] fitted on train "
        "only -> inner GridSearchCV -> fit -> predict untouched test"
    ),
    "WRONG_SMOTE_FIRST": (
        "fit impute/encode/scale on ALL 303 rows -> SMOTE ALL rows 303->432 "
        "-> outer split 432 -> inner GridSearchCV -> fit -> predict test, "
        "including 129 synthetic rows"
    ),
    "WRONG_SELECT_FIRST": (
        "SelectKBest(f_classif, k=20) on ALL 303 labels -> outer split 20 "
        "columns -> in-fold scale -> inner GridSearchCV -> fit -> predict test"
    ),
    "WRONG_BOTH": (
        "SelectKBest(f_classif, k=20) on ALL 303 labels -> global scale -> "
        "SMOTE ALL rows 303->432 -> outer split 432 -> inner GridSearchCV -> "
        "fit -> predict test, including 129 synthetic rows"
    ),
}
N_FEATURES = {
    "CORRECT": 54,
    "SMOTE_IN_FOLDS": 54,
    "WRONG_SMOTE_FIRST": 54,
    "WRONG_SELECT_FIRST": 20,
    "WRONG_BOTH": 20,
}
K_SELECT = 20


def load_inputs() -> tuple[pd.DataFrame, pd.Series, dict[str, list[str]]]:
    data = pd.read_csv(DATA_PATH)
    y = data["target"].astype(int).reset_index(drop=True)
    X = data.drop(columns=["target"]).reset_index(drop=True)
    if not X.index.equals(pd.RangeIndex(len(X))):
        raise RuntimeError("X index is not 0..n-1; row IDs would not match the CSV")
    if sorted(y.unique()) != [0, 1]:
        raise RuntimeError(f"target must be 0/1, found {sorted(y.unique())}")

    groups = yaml.safe_load(GROUPS_PATH.read_text(encoding="utf-8"))
    feature_sets = build_feature_sets(groups, list(X.columns))
    return X, y, feature_sets


def outer_splits(X: pd.DataFrame, y: pd.Series) -> list[tuple[np.ndarray, np.ndarray]]:
    cv = RepeatedStratifiedKFold(
        n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED
    )
    return list(cv.split(X, y))


def inner_search(estimator, model_name: str) -> GridSearchCV:
    return GridSearchCV(
        estimator=estimator,
        param_grid=PARAM_GRIDS[model_name],
        scoring="roc_auc",
        cv=StratifiedKFold(
            n_splits=INNER_SPLITS, shuffle=True, random_state=SEED
        ),
        refit=True,
        n_jobs=1,
        error_score="raise",
    )


def positive_class_column(estimator) -> int:
    model = estimator.named_steps["model"] if hasattr(estimator, "named_steps") else estimator
    classes = list(getattr(model, "classes_", []))
    if classes != [0, 1]:
        raise RuntimeError(f"unexpected class order from predict_proba: {classes}")
    return 1


def effective_frame(X: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    return X[columns].drop(
        columns=[column for column in DROP_COLUMNS if column in columns]
    )


def global_encoded(
    X: pd.DataFrame, columns: list[str], scale: bool
) -> tuple[pd.DataFrame, list[str]]:
    """Fit impute/one-hot/(scale) on ALL rows. Deliberately leaky in WRONG_*."""
    effective = SexTypoFixer().fit_transform(effective_frame(X, columns))
    numeric, categorical = split_feature_types(effective)
    preprocessor = build_preprocessor(numeric, categorical, scale=scale)
    encoded = preprocessor.fit_transform(effective)
    names = list(preprocessor.get_feature_names_out())
    return pd.DataFrame(encoded, columns=names), names


def check_smote_output(
    before: np.ndarray,
    y_before: np.ndarray,
    after: np.ndarray,
    y_after: np.ndarray,
    variant: str,
    model_name: str,
) -> None:
    before = np.asarray(before)
    after = np.asarray(after)
    y_before = np.asarray(y_before, dtype=int)
    y_after = np.asarray(y_after, dtype=int)
    counts = np.bincount(y_before, minlength=2)
    expected = 2 * int(counts.max())
    if len(after) != expected:
        raise RuntimeError(f"{variant}/{model_name}: {len(after)} rows, expected {expected}")
    if not np.array_equal(y_after[: len(y_before)], y_before):
        raise RuntimeError(f"{variant}/{model_name}: original labels were reordered")
    if not np.allclose(after[: len(before)], before, rtol=0.0, atol=0.0):
        raise RuntimeError(f"{variant}/{model_name}: original rows were changed")
    minority = int(np.argmin(counts))
    if not np.all(y_after[len(y_before) :] == minority):
        raise RuntimeError(f"{variant}/{model_name}: synthetic labels are not minority class")
    print(
        f"[verify] {variant:<18} {MODEL_LABELS[model_name]:<13} "
        f"{len(y_before)} -> {len(y_after)} rows; class counts "
        f"1={int((y_after == 1).sum())}, 0={int((y_after == 0).sum())}; "
        f"original rows unchanged; synthetic label={minority}"
    )


def load_correct_oof() -> pd.DataFrame:
    stage2 = pd.read_csv(STAGE2_OOF_PATH)
    if "feature_set" not in stage2.columns:
        raise RuntimeError("Stage 2 OOF file has no feature_set column")
    part = stage2[stage2["feature_set"] == "D_all"].copy()
    expected = 303 * N_REPEATS
    for model_name in MODEL_NAMES:
        sub = part[part["model"] == model_name]
        if len(sub) != expected:
            raise RuntimeError(f"CORRECT/{model_name}: {len(sub)} rows, expected {expected}")
        if sub["row_id"].nunique() != 303:
            raise RuntimeError(f"CORRECT/{model_name}: not all 303 patients covered")
        repeats = sub.groupby(["repeat", "row_id"]).size()
        if not (repeats == 1).all():
            raise RuntimeError(f"CORRECT/{model_name}: duplicate predictions")

    part["variant"] = "CORRECT"
    part["eval_row_id"] = part["row_id"].astype(int)
    part["is_synthetic"] = False
    part = part[
        [
            "variant",
            "model",
            "row_id",
            "eval_row_id",
            "is_synthetic",
            "repeat",
            "fold",
            "y_true",
            "y_prob",
        ]
    ].copy()

    # The loaded OOF must reproduce the published Stage 2 set-D AUCs.
    published = pd.read_csv(STAGE2_RESULTS_PATH)
    for model_name in MODEL_NAMES:
        sub = part[part["model"] == model_name]
        actual = float(
            compute_metrics(sub["y_true"].to_numpy(), sub["y_prob"].to_numpy())["roc_auc"]
        )
        expected_auc = float(
            published[
                (published["feature_set"] == "D_all")
                & (published["model"] == model_name)
                & (published["metric"] == "roc_auc")
            ]["value"].iloc[0]
        )
        if abs(actual - expected_auc) > 5e-6:
            raise RuntimeError(
                f"CORRECT/{model_name}: AUC {actual:.9f} != Stage 2 {expected_auc:.9f}"
            )
        print(
            f"[verify] CORRECT            {MODEL_LABELS[model_name]:<13} "
            f"loaded Stage 2 OOF: {len(sub)} rows, AUC {actual:.6f} "
            f"(stage2_results.csv {expected_auc:.6f})"
        )
    return part


def split_signature(oof: pd.DataFrame) -> pd.DataFrame:
    return (
        oof[["model", "row_id", "repeat", "fold"]]
        .drop_duplicates()
        .sort_values(["model", "repeat", "fold", "row_id"])
        .reset_index(drop=True)
    )


def assert_same_303_splits(
    oof: pd.DataFrame, correct_oof: pd.DataFrame, variant: str
) -> None:
    if not split_signature(oof).equals(split_signature(correct_oof)):
        raise RuntimeError(f"{variant}: outer splits differ from Stage 2")
    print(f"[verify] {variant:<18} outer 303-row splits identical to Stage 2")


def run_smote_in_folds(
    X: pd.DataFrame, y: pd.Series, columns: list[str]
) -> pd.DataFrame:
    """Valid: SMOTE is fitted only on each outer training fold."""
    X_subset = X[columns]
    effective = effective_frame(X, columns)
    numeric, categorical = split_feature_types(effective)
    splits = outer_splits(X_subset, y)
    frames: list[pd.DataFrame] = []

    for model_name in MODEL_NAMES:
        started = time.perf_counter()
        pipeline = ImbPipeline(
            [
                ("drop_constant", ColumnDropper()),
                ("fix_sex", SexTypoFixer()),
                (
                    "prep",
                    build_preprocessor(
                        numeric,
                        categorical,
                        scale=(model_name == "logreg"),
                    ),
                ),
                ("smote", SMOTE(random_state=SEED)),
                ("model", make_estimator(model_name)),
            ]
        )
        search = inner_search(pipeline, model_name)

        for split_index, (train_index, test_index) in enumerate(splits):
            search.fit(X_subset.iloc[train_index], y.iloc[train_index])
            probabilities = search.predict_proba(X_subset.iloc[test_index])[
                :, positive_class_column(search.best_estimator_)
            ]
            if np.any(test_index >= len(X)):
                raise RuntimeError("SMOTE_IN_FOLDS scored a non-original row")
            frames.append(
                pd.DataFrame(
                    {
                        "variant": "SMOTE_IN_FOLDS",
                        "model": model_name,
                        "row_id": X_subset.index[test_index],
                        "eval_row_id": X_subset.index[test_index],
                        "is_synthetic": False,
                        "repeat": split_index // N_SPLITS,
                        "fold": split_index % N_SPLITS,
                        "y_true": y.iloc[test_index].to_numpy(),
                        "y_prob": probabilities,
                    }
                )
            )
        print(
            f"[run] SMOTE_IN_FOLDS     {MODEL_LABELS[model_name]:<13} "
            f"{time.perf_counter() - started:6.1f}s"
        )
    return pd.concat(frames, ignore_index=True)


# =============================================================================
# INTENTIONALLY LEAKY, FOR AUDIT ONLY
# WRONG_SMOTE_FIRST: preprocess and SMOTE the whole dataset before any split.
# Every outer test fold is scored on original AND synthetic rows. This is the
# mistake being measured, not a method we recommend.
# =============================================================================
def run_wrong_smote_first(
    X: pd.DataFrame, y: pd.Series, columns: list[str]
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    print("[warn] WRONG_SMOTE_FIRST is INTENTIONALLY LEAKY, FOR AUDIT ONLY")

    for model_name in MODEL_NAMES:
        started = time.perf_counter()
        # INTENTIONALLY LEAKY, FOR AUDIT ONLY: global preprocessing before split.
        encoded, names = global_encoded(
            X, columns, scale=(model_name == "logreg")
        )
        smote = SMOTE(random_state=SEED)
        resampled, y_resampled = smote.fit_resample(
            encoded.to_numpy(), y.to_numpy()
        )
        resampled = pd.DataFrame(resampled, columns=names)
        y_resampled = pd.Series(y_resampled, name="target")
        check_smote_output(
            encoded.to_numpy(),
            y.to_numpy(),
            resampled.to_numpy(),
            y_resampled.to_numpy(),
            "WRONG_SMOTE_FIRST",
            model_name,
        )

        splits = outer_splits(resampled, y_resampled)
        pipeline = Pipeline([("model", make_estimator(model_name))])
        search = inner_search(pipeline, model_name)
        synthetic_per_fold: list[int] = []

        for split_index, (train_index, test_index) in enumerate(splits):
            search.fit(resampled.iloc[train_index], y_resampled.iloc[train_index])
            probabilities = search.predict_proba(resampled.iloc[test_index])[
                :, positive_class_column(search.best_estimator_)
            ]
            synthetic = int(np.sum(test_index >= len(X)))
            if synthetic == 0:
                raise RuntimeError("WRONG_SMOTE_FIRST test fold has no synthetic rows")
            synthetic_per_fold.append(synthetic)
            original = test_index < len(X)
            frames.append(
                pd.DataFrame(
                    {
                        "variant": "WRONG_SMOTE_FIRST",
                        "model": model_name,
                        "row_id": np.where(original, test_index, -1),
                        "eval_row_id": test_index,
                        "is_synthetic": ~original,
                        "repeat": split_index // N_SPLITS,
                        "fold": split_index % N_SPLITS,
                        "y_true": y_resampled.iloc[test_index].to_numpy(),
                        "y_prob": probabilities,
                    }
                )
            )
        print(
            f"[verify] WRONG_SMOTE_FIRST {MODEL_LABELS[model_name]:<13} "
            f"synthetic rows scored per test fold: "
            f"{min(synthetic_per_fold)}-{max(synthetic_per_fold)} "
            f"({np.mean(synthetic_per_fold):.1f} avg)"
        )
        print(
            f"[run] WRONG_SMOTE_FIRST  {MODEL_LABELS[model_name]:<13} "
            f"{time.perf_counter() - started:6.1f}s"
        )
    return pd.concat(frames, ignore_index=True)


# =============================================================================
# INTENTIONALLY LEAKY, FOR AUDIT ONLY
# WRONG_SELECT_FIRST: SelectKBest(f_classif) sees all 303 labels before any
# split. The selected 20 encoded columns are then evaluated with normal
# in-fold CV, so the only difference from CORRECT is the selection leak.
# =============================================================================
def run_wrong_select_first(
    X: pd.DataFrame, y: pd.Series, columns: list[str], correct_oof: pd.DataFrame
) -> pd.DataFrame:
    print("[warn] WRONG_SELECT_FIRST is INTENTIONALLY LEAKY, FOR AUDIT ONLY")
    # INTENTIONALLY LEAKY, FOR AUDIT ONLY: selector fitted on all labels.
    encoded, names = global_encoded(X, columns, scale=False)
    selector = SelectKBest(score_func=f_classif, k=K_SELECT)
    selected_array = selector.fit_transform(encoded, y)
    selected_index = selector.get_support(indices=True)
    selected_names = [names[index] for index in selected_index]
    if selected_array.shape != (len(X), K_SELECT):
        raise RuntimeError(f"SelectKBest produced {selected_array.shape}, expected 20 columns")
    print(
        f"[verify] WRONG_SELECT_FIRST SelectKBest fitted once on ALL {len(X)} "
        f"rows x {encoded.shape[1]} encoded columns; selected {K_SELECT} columns:"
    )
    print("         " + ", ".join(selected_names))

    selected = pd.DataFrame(selected_array, columns=selected_names)
    splits = outer_splits(selected, y)
    frames: list[pd.DataFrame] = []

    for model_name in MODEL_NAMES:
        started = time.perf_counter()
        steps = []
        if model_name == "logreg":
            steps.append(("scale", StandardScaler()))
        steps.append(("model", make_estimator(model_name)))
        search = inner_search(Pipeline(steps), model_name)

        for split_index, (train_index, test_index) in enumerate(splits):
            search.fit(selected.iloc[train_index], y.iloc[train_index])
            probabilities = search.predict_proba(selected.iloc[test_index])[
                :, positive_class_column(search.best_estimator_)
            ]
            frames.append(
                pd.DataFrame(
                    {
                        "variant": "WRONG_SELECT_FIRST",
                        "model": model_name,
                        "row_id": selected.index[test_index],
                        "eval_row_id": selected.index[test_index],
                        "is_synthetic": False,
                        "repeat": split_index // N_SPLITS,
                        "fold": split_index % N_SPLITS,
                        "y_true": y.iloc[test_index].to_numpy(),
                        "y_prob": probabilities,
                    }
                )
            )
        print(
            f"[run] WRONG_SELECT_FIRST {MODEL_LABELS[model_name]:<13} "
            f"{time.perf_counter() - started:6.1f}s"
        )

    oof = pd.concat(frames, ignore_index=True)
    assert_same_303_splits(oof, correct_oof, "WRONG_SELECT_FIRST")
    return oof


# =============================================================================
# INTENTIONALLY LEAKY, FOR AUDIT ONLY
# WRONG_BOTH: feature selection sees all labels, then SMOTE sees all rows,
# then CV starts. This combines both mistakes.
# =============================================================================
def run_wrong_both(
    X: pd.DataFrame, y: pd.Series, columns: list[str]
) -> pd.DataFrame:
    print("[warn] WRONG_BOTH is INTENTIONALLY LEAKY, FOR AUDIT ONLY")
    # INTENTIONALLY LEAKY, FOR AUDIT ONLY: selection on all labels.
    encoded, names = global_encoded(X, columns, scale=False)
    selector = SelectKBest(score_func=f_classif, k=K_SELECT)
    selected_array = selector.fit_transform(encoded, y)
    selected_index = selector.get_support(indices=True)
    selected_names = [names[index] for index in selected_index]
    if selected_array.shape != (len(X), K_SELECT):
        raise RuntimeError(f"SelectKBest produced {selected_array.shape}, expected 20 columns")
    print(
        f"[verify] WRONG_BOTH         SelectKBest fitted once on ALL {len(X)} "
        f"labels; selected {K_SELECT} columns: {', '.join(selected_names)}"
    )

    frames: list[pd.DataFrame] = []
    for model_name in MODEL_NAMES:
        started = time.perf_counter()
        model_matrix = np.asarray(selected_array, dtype=float)
        if model_name == "logreg":
            # INTENTIONALLY LEAKY, FOR AUDIT ONLY: global scaling before SMOTE.
            model_matrix = StandardScaler().fit_transform(model_matrix)
        # INTENTIONALLY LEAKY, FOR AUDIT ONLY: SMOTE on all rows before split.
        smote = SMOTE(random_state=SEED)
        resampled, y_resampled = smote.fit_resample(
            model_matrix, y.to_numpy()
        )
        resampled = pd.DataFrame(resampled, columns=selected_names)
        y_resampled = pd.Series(y_resampled, name="target")
        check_smote_output(
            model_matrix,
            y.to_numpy(),
            resampled.to_numpy(),
            y_resampled.to_numpy(),
            "WRONG_BOTH",
            model_name,
        )

        splits = outer_splits(resampled, y_resampled)
        pipeline = Pipeline([("model", make_estimator(model_name))])
        search = inner_search(pipeline, model_name)
        synthetic_per_fold: list[int] = []

        for split_index, (train_index, test_index) in enumerate(splits):
            search.fit(resampled.iloc[train_index], y_resampled.iloc[train_index])
            probabilities = search.predict_proba(resampled.iloc[test_index])[
                :, positive_class_column(search.best_estimator_)
            ]
            synthetic = int(np.sum(test_index >= len(X)))
            if synthetic == 0:
                raise RuntimeError("WRONG_BOTH test fold has no synthetic rows")
            synthetic_per_fold.append(synthetic)
            original = test_index < len(X)
            frames.append(
                pd.DataFrame(
                    {
                        "variant": "WRONG_BOTH",
                        "model": model_name,
                        "row_id": np.where(original, test_index, -1),
                        "eval_row_id": test_index,
                        "is_synthetic": ~original,
                        "repeat": split_index // N_SPLITS,
                        "fold": split_index % N_SPLITS,
                        "y_true": y_resampled.iloc[test_index].to_numpy(),
                        "y_prob": probabilities,
                    }
                )
            )
        print(
            f"[verify] WRONG_BOTH         {MODEL_LABELS[model_name]:<13} "
            f"synthetic rows scored per test fold: "
            f"{min(synthetic_per_fold)}-{max(synthetic_per_fold)} "
            f"({np.mean(synthetic_per_fold):.1f} avg)"
        )
        print(
            f"[run] WRONG_BOTH         {MODEL_LABELS[model_name]:<13} "
            f"{time.perf_counter() - started:6.1f}s"
        )
    return pd.concat(frames, ignore_index=True)


def bootstrap_draws(
    oof: pd.DataFrame,
    unit_column: str,
    y_unit: np.ndarray,
    boot_index: np.ndarray,
    variant: str,
) -> dict[str, dict[str, np.ndarray]]:
    """Cluster bootstrap: resample units and keep all 5 repeat predictions."""
    draws: dict[str, dict[str, np.ndarray]] = {}
    for model_name in MODEL_NAMES:
        part = oof[oof["model"] == model_name]
        matrix = (
            part.pivot(index=unit_column, columns="repeat", values="y_prob")
            .sort_index()
            .to_numpy()
        )
        if matrix.shape != (len(y_unit), N_REPEATS):
            raise RuntimeError(
                f"{variant}/{model_name}: bootstrap matrix {matrix.shape}, "
                f"expected {(len(y_unit), N_REPEATS)}"
            )
        metric_draws = {metric: np.empty(N_BOOTSTRAP) for metric in METRICS}
        for index in range(N_BOOTSTRAP):
            selected = boot_index[index]
            probabilities = matrix[selected].reshape(-1)
            targets = np.repeat(y_unit[selected], N_REPEATS)
            values = compute_metrics(targets, probabilities)
            for metric in METRICS:
                metric_draws[metric][index] = values[metric]
        draws[model_name] = metric_draws
        nan_fraction = max(
            float(np.isnan(metric_draws[metric]).mean()) for metric in METRICS
        )
        if nan_fraction > 0.01:
            print(
                f"[warn] {variant}/{model_name}: {nan_fraction:.1%} of bootstrap "
                "draws had a single class; CIs use valid draws."
            )
    return draws


def build_results(
    oofs: dict[str, pd.DataFrame],
    draws: dict[str, dict[str, dict[str, np.ndarray]]],
) -> pd.DataFrame:
    records = []
    for variant in VARIANTS:
        oof = oofs[variant]
        unit_column = "eval_row_id" if variant in ("WRONG_SMOTE_FIRST", "WRONG_BOTH") else "row_id"
        for model_name in MODEL_NAMES:
            part = oof[oof["model"] == model_name]
            point = compute_metrics(
                part["y_true"].to_numpy(), part["y_prob"].to_numpy()
            )
            for metric in METRICS:
                values = draws[variant][model_name][metric]
                valid = values[~np.isnan(values)]
                if len(valid):
                    low, high = np.percentile(valid, [2.5, 97.5])
                else:
                    low = high = float("nan")
                records.append(
                    {
                        "variant": variant,
                        "model": model_name,
                        "metric": metric,
                        "value": point[metric],
                        "ci_low": float(low),
                        "ci_high": float(high),
                        "n_predictions": len(part),
                        "n_units": int(part[unit_column].nunique()),
                        "n_features": N_FEATURES[variant],
                        "leaky": LEAKY[variant],
                        "pipeline_order": PIPELINE_ORDERS[variant],
                    }
                )
    return pd.DataFrame(records)


def build_inflation(
    results: pd.DataFrame,
    correct_draws: dict[str, dict[str, np.ndarray]],
    variant_draws: dict[str, dict[str, dict[str, np.ndarray]]],
) -> pd.DataFrame:
    lookup = {
        (row["variant"], row["model"], row["metric"]): row
        for _, row in results.iterrows()
    }
    records = []
    for variant in WRONG_VARIANTS:
        paired = variant == "WRONG_SELECT_FIRST"
        for model_name in MODEL_NAMES:
            for metric in METRICS:
                correct = lookup[("CORRECT", model_name, metric)]
                wrong = lookup[(variant, model_name, metric)]
                difference = (
                    variant_draws[variant][model_name][metric]
                    - correct_draws[model_name][metric]
                )
                valid = difference[~np.isnan(difference)]
                if len(valid):
                    low, high = np.percentile(valid, [2.5, 97.5])
                else:
                    low = high = float("nan")
                records.append(
                    {
                        "wrong_variant": variant,
                        "model": model_name,
                        "metric": metric,
                        "correct_value": float(correct["value"]),
                        "wrong_value": float(wrong["value"]),
                        "inflation": float(wrong["value"] - correct["value"]),
                        "ci_low": float(low),
                        "ci_high": float(high),
                        "paired": paired,
                        "ci_method": (
                            "paired patient bootstrap (same 303 patients)"
                            if paired
                            else "independent bootstrap (303 patients vs 432 eval rows)"
                        ),
                    }
                )
    return pd.DataFrame(records)


def format_metric_table(results: pd.DataFrame, metric: str) -> pd.DataFrame:
    subset = results[results["metric"] == metric]
    table = pd.DataFrame(index=list(VARIANTS))
    table.index.name = "variant"
    for model_name in MODEL_NAMES:
        cells = []
        for variant in VARIANTS:
            row = subset[
                (subset["variant"] == variant) & (subset["model"] == model_name)
            ].iloc[0]
            cells.append(
                f"{row['value']:.3f} [{row['ci_low']:.3f}, {row['ci_high']:.3f}]"
            )
        table[MODEL_LABELS[model_name]] = cells
    return table


def format_mean_inflation(inflation: pd.DataFrame) -> pd.DataFrame:
    table = (
        inflation.groupby(["wrong_variant", "metric"])["inflation"]
        .mean()
        .unstack()
        .reindex(columns=list(METRICS))
    )
    table.index.name = "wrong_variant"
    return table.map(lambda value: f"{value:+.3f}")


def plot_leakage(results: pd.DataFrame, path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(14.5, 5.8))
    x = np.arange(len(MODEL_NAMES))
    width = 0.8 / len(VARIANTS)

    for axis, metric in zip(axes, ("roc_auc", "accuracy")):
        subset = results[results["metric"] == metric]
        for model_index, model_name in enumerate(MODEL_NAMES):
            for variant_index, variant in enumerate(VARIANTS):
                row = subset[
                    (subset["variant"] == variant) & (subset["model"] == model_name)
                ].iloc[0]
                value = float(row["value"])
                lower = max(value - float(row["ci_low"]), 0.0)
                upper = max(float(row["ci_high"]) - value, 0.0)
                offset = (variant_index - (len(VARIANTS) - 1) / 2) * width
                axis.bar(
                    model_index + offset,
                    value,
                    width,
                    color=VARIANT_COLORS[variant],
                    edgecolor="#222222",
                    linewidth=0.4,
                    yerr=np.array([[lower], [upper]]),
                    capsize=2,
                    error_kw={"elinewidth": 0.9, "ecolor": "#333333"},
                )
        axis.set_xticks(x)
        axis.set_xticklabels([MODEL_LABELS[model] for model in MODEL_NAMES])
        axis.set_title(
            ("ROC-AUC" if metric == "roc_auc" else "Accuracy")
            + " (pooled OOF, 95% bootstrap CI)"
        )
        axis.set_ylabel("ROC-AUC" if metric == "roc_auc" else "Accuracy")
        axis.grid(axis="y", alpha=0.25)
        for boundary in np.arange(0.5, len(MODEL_NAMES) - 0.5, 1.0):
            axis.axvline(boundary, color="#888888", linewidth=0.6, alpha=0.5)

        values = subset["value"].to_numpy()
        lows = subset["ci_low"].to_numpy()
        highs = subset["ci_high"].to_numpy()
        span_low = min(float(np.nanmin(lows)), float(np.nanmin(values)))
        span_high = max(float(np.nanmax(highs)), float(np.nanmax(values)))
        padding = max(0.015, (span_high - span_low) * 0.25)
        axis.set_ylim(max(0.0, span_low - padding), min(1.0, span_high + padding))

    handles = [
        Patch(facecolor=VARIANT_COLORS[variant], edgecolor="#222222", label=VARIANT_LABELS[variant])
        for variant in VARIANTS
    ]
    figure.legend(
        handles=handles,
        loc="lower center",
        ncol=len(VARIANTS),
        frameon=False,
        fontsize=9,
    )
    figure.suptitle(
        "Stage 3 leakage audit - deliberately wrong pipelines inflate reported scores",
        fontsize=13,
    )
    figure.text(
        0.01,
        0.005,
        "Green = valid (CORRECT and SMOTE_IN_FOLDS). Red/orange = INTENTIONALLY LEAKY, FOR AUDIT ONLY. "
        "Y-axes start near the observed range, not at zero.",
        fontsize=8,
        color="#555555",
    )
    figure.tight_layout(rect=(0, 0.12, 1, 0.94))
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=170)
    plt.close(figure)


def print_order_audit() -> None:
    print("\n" + "=" * 100)
    print("STAGE 3 VARIANT ORDER AUDIT (the wrong orders are the experiment)")
    print("=" * 100)
    for variant in VARIANTS:
        flag = "LEAKY" if LEAKY[variant] else "valid"
        print(f"{variant:<18} [{flag:5s}] {PIPELINE_ORDERS[variant]}")


def print_summary(
    results: pd.DataFrame,
    inflation: pd.DataFrame,
    control_diff: dict[str, dict[str, float]],
) -> None:
    print("\n" + "=" * 100)
    print("STAGE 3 SUMMARY - pooled OOF, threshold 0.5, 1000 bootstrap resamples")
    print("=" * 100)
    print("\nROC-AUC (95% CI):")
    print(format_metric_table(results, "roc_auc").to_string())
    print("\nAccuracy (95% CI):")
    print(format_metric_table(results, "accuracy").to_string())
    print("\nMean inflation vs CORRECT (wrong - correct; average over 3 models):")
    print(format_mean_inflation(inflation).to_string())
    print("\nPer-model inflation values and CIs are in reports/stage3_inflation.csv.")

    means = inflation.groupby(["wrong_variant", "metric"])["inflation"].mean()
    def mean_value(variant: str, metric: str) -> float:
        return float(means.loc[(variant, metric)])

    print("\n4-line plain-English summary:")
    print(
        f"1. SMOTE on all 303 rows before splitting changed mean ROC-AUC by "
        f"{mean_value('WRONG_SMOTE_FIRST', 'roc_auc'):+.3f} and mean accuracy by "
        f"{mean_value('WRONG_SMOTE_FIRST', 'accuracy'):+.3f} across the three models."
    )
    print(
        f"2. Selecting the top 20 features on all labels changed mean ROC-AUC by "
        f"{mean_value('WRONG_SELECT_FIRST', 'roc_auc'):+.3f} and mean accuracy by "
        f"{mean_value('WRONG_SELECT_FIRST', 'accuracy'):+.3f}."
    )
    print(
        f"3. Doing both changed mean ROC-AUC by "
        f"{mean_value('WRONG_BOTH', 'roc_auc'):+.3f} and mean accuracy by "
        f"{mean_value('WRONG_BOTH', 'accuracy'):+.3f}; recall changed by "
        f"{mean_value('WRONG_BOTH', 'recall'):+.3f} and F1 by "
        f"{mean_value('WRONG_BOTH', 'f1'):+.3f}."
    )
    print(
        f"4. SMOTE inside training folds (the valid version) moved mean ROC-AUC by "
        f"{control_diff['mean']['roc_auc']:+.3f} and mean accuracy by "
        f"{control_diff['mean']['accuracy']:+.3f} vs CORRECT, much smaller than the "
        f"SMOTE-first gaps of {mean_value('WRONG_SMOTE_FIRST', 'roc_auc'):+.3f} "
        f"ROC-AUC and {mean_value('WRONG_SMOTE_FIRST', 'accuracy'):+.3f} accuracy."
    )


def main() -> None:
    started = time.perf_counter()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    X, y, feature_sets = load_inputs()
    columns = feature_sets["D_all"]
    print("Stage 3 - leakage audit on Z-Alizadeh Sani (feature set D)")
    print(
        f"Data: {DATA_PATH.relative_to(ROOT)} - {len(X)} patients, "
        f"{len(columns)} features (54 after constant drop), "
        f"{int(y.sum())} CAD / {int((y == 0).sum())} normal"
    )
    print(
        f"Outer CV: {N_SPLITS}-fold x {N_REPEATS} repeats (seed {SEED}); "
        f"inner {INNER_SPLITS}-fold GridSearchCV; same grids as Stage 2"
    )
    print_order_audit()

    oofs: dict[str, pd.DataFrame] = {}
    oofs["CORRECT"] = load_correct_oof()
    oofs["SMOTE_IN_FOLDS"] = run_smote_in_folds(X, y, columns)
    assert_same_303_splits(oofs["SMOTE_IN_FOLDS"], oofs["CORRECT"], "SMOTE_IN_FOLDS")
    oofs["WRONG_SMOTE_FIRST"] = run_wrong_smote_first(X, y, columns)
    oofs["WRONG_SELECT_FIRST"] = run_wrong_select_first(
        X, y, columns, oofs["CORRECT"]
    )
    oofs["WRONG_BOTH"] = run_wrong_both(X, y, columns)

    for variant, oof in oofs.items():
        if oof["y_prob"].isna().any() or not oof["y_prob"].between(0, 1).all():
            raise RuntimeError(f"{variant}: invalid probabilities")
        expected_units = 432 if variant in ("WRONG_SMOTE_FIRST", "WRONG_BOTH") else 303
        unit_column = "eval_row_id" if expected_units == 432 else "row_id"
        for model_name in MODEL_NAMES:
            part = oof[oof["model"] == model_name]
            if len(part) != expected_units * N_REPEATS:
                raise RuntimeError(
                    f"{variant}/{model_name}: {len(part)} rows, "
                    f"expected {expected_units * N_REPEATS}"
                )
            if part[unit_column].nunique() != expected_units:
                raise RuntimeError(f"{variant}/{model_name}: incomplete coverage")
            if not (part.groupby(["repeat", unit_column]).size() == 1).all():
                raise RuntimeError(f"{variant}/{model_name}: duplicate predictions")
            labels = part.groupby(unit_column)["y_true"].nunique()
            if (labels != 1).any():
                raise RuntimeError(f"{variant}/{model_name}: inconsistent labels")
        print(
            f"[check] {variant:<18} coverage OK: {expected_units} units x "
            f"{N_REPEATS} repeats x {len(MODEL_NAMES)} models"
        )

    oof_all = pd.concat(oofs.values(), ignore_index=True)
    oof_all = oof_all.sort_values(
        ["variant", "model", "repeat", "fold", "eval_row_id"]
    ).reset_index(drop=True)
    oof_all.to_csv(OOF_PATH, index=False, float_format="%.6f")
    print(f"[saved] {OOF_PATH.relative_to(ROOT)} ({len(oof_all):,} rows)")

    print("\nBootstrapping 95% CIs (1000 resamples)...")
    rng_patient = np.random.default_rng(SEED)
    boot_patient = rng_patient.integers(0, len(X), size=(N_BOOTSTRAP, len(X)))
    rng_rows = np.random.default_rng(SEED)
    boot_rows = rng_rows.integers(0, 432, size=(N_BOOTSTRAP, 432))

    draws: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    correct_oof = oofs["CORRECT"]
    draws["CORRECT"] = bootstrap_draws(
        correct_oof, "row_id", y.to_numpy(), boot_patient, "CORRECT"
    )
    draws["SMOTE_IN_FOLDS"] = bootstrap_draws(
        oofs["SMOTE_IN_FOLDS"], "row_id", y.to_numpy(), boot_patient, "SMOTE_IN_FOLDS"
    )
    draws["WRONG_SELECT_FIRST"] = bootstrap_draws(
        oofs["WRONG_SELECT_FIRST"], "row_id", y.to_numpy(), boot_patient, "WRONG_SELECT_FIRST"
    )

    for variant in ("WRONG_SMOTE_FIRST", "WRONG_BOTH"):
        oof = oofs[variant]
        y_eval = (
            oof.groupby("eval_row_id")["y_true"].first().sort_index().to_numpy()
        )
        if len(y_eval) != 432:
            raise RuntimeError(f"{variant}: expected 432 evaluation rows")
        if not np.array_equal(y_eval[: len(y)], y.to_numpy()):
            raise RuntimeError(f"{variant}: original rows are not first")
        if not np.all(y_eval[len(y) :] == 0):
            raise RuntimeError(f"{variant}: synthetic rows are not class 0")
        draws[variant] = bootstrap_draws(
            oof, "eval_row_id", y_eval, boot_rows, variant
        )

    results = build_results(oofs, draws)
    results.to_csv(RESULTS_PATH, index=False, float_format="%.6f")
    print(f"[saved] {RESULTS_PATH.relative_to(ROOT)} ({len(results)} rows)")

    inflation = build_inflation(results, draws["CORRECT"], draws)
    inflation.to_csv(INFLATION_PATH, index=False, float_format="%.6f")
    print(f"[saved] {INFLATION_PATH.relative_to(ROOT)} ({len(inflation)} rows)")

    control_diff = {"mean": {}}
    for metric in ("roc_auc", "accuracy"):
        diffs = [
            float(
                results[
                    (results["variant"] == "SMOTE_IN_FOLDS")
                    & (results["model"] == model_name)
                    & (results["metric"] == metric)
                ]["value"].iloc[0]
                - results[
                    (results["variant"] == "CORRECT")
                    & (results["model"] == model_name)
                    & (results["metric"] == metric)
                ]["value"].iloc[0]
            )
            for model_name in MODEL_NAMES
        ]
        control_diff["mean"][metric] = float(np.mean(diffs))

    plot_leakage(results, FIGURE_PATH)
    print(f"[saved] {FIGURE_PATH.relative_to(ROOT)}")
    print_summary(results, inflation, control_diff)
    print(f"\nTotal runtime: {time.perf_counter() - started:.1f}s")


if __name__ == "__main__":
    main()
