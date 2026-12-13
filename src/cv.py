"""Nested-CV engine and leakage-safe preprocessing for Stage 2.

WHY the design looks like this:
- 303 rows means a single holdout is unreliable, and tuning on the test fold
  inflates AUC. Every outer fold therefore runs its own inner GridSearchCV
  (nested CV).
- Every data-dependent step (impute, scale, one-hot) lives inside a sklearn
  Pipeline, so it is fitted on the outer training fold only.
- The constant column is removed by a pipeline step instead of editing the CSV,
  so data/processed/zas_clean.csv stays exactly as Stage 1 produced it.
- Sex spelling is fixed by a transformer for the same reason; the on-disk file
  keeps the source typo.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

SEED = 42
N_SPLITS = 5
N_REPEATS = 5
INNER_SPLITS = 3

# Domain groups are fixed a priori by configs/feature_groups.yaml. Selecting
# columns by group is experimental design, not data-driven feature selection.
FEATURE_SET_SPECS = {
    "A_demo_symptoms": ("demographics", "symptoms_exam"),
    "B_plus_ecg": ("demographics", "symptoms_exam", "ecg"),
    "C_plus_lab_echo": ("demographics", "symptoms_exam", "lab_echo"),
    "D_all": ("demographics", "symptoms_exam", "ecg", "lab_echo"),
}
FEATURE_SET_LABELS = {
    "A_demo_symptoms": "A: demo+symptoms",
    "B_plus_ecg": "B: +ECG",
    "C_plus_lab_echo": "C: +lab/echo",
    "D_all": "D: all four",
}
GROUP_ORDER = ("demographics", "symptoms_exam", "ecg", "lab_echo")

# Verified constant in UCI 411; dropped inside every fold, not from the CSV.
DROP_COLUMNS = ("Exertional CP",)

MODEL_NAMES = ("logreg", "random_forest", "xgboost")
MODEL_LABELS = {
    "logreg": "LogReg",
    "random_forest": "RandomForest",
    "xgboost": "XGBoost",
}

# Small grids on purpose: 303 rows, and the whole nested run must stay well
# under the 15-minute budget. n_estimators is fixed to keep the grids tiny.
PARAM_GRIDS = {
    "logreg": {"model__C": [0.01, 0.1, 1.0, 10.0]},
    "random_forest": {"model__max_depth": [None, 6, 12]},
    "xgboost": {
        "model__max_depth": [2, 4],
        "model__learning_rate": [0.05, 0.1],
    },
}


class ColumnDropper(BaseEstimator, TransformerMixin):
    """Drop fixed, known-useless columns (zero variance) inside the pipeline."""

    def __init__(self, columns: tuple[str, ...] = DROP_COLUMNS):
        self.columns = columns

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "ColumnDropper":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        present = [column for column in self.columns if column in X.columns]
        return X.drop(columns=present)


class SexTypoFixer(BaseEstimator, TransformerMixin):
    """Map the source typo 'Fmale' to 'Female' inside the pipeline.

    WHY: the typo must not create a third category, but fixing the CSV would
    edit Stage 1 output. This keeps the correction fold-local and auditable.
    """

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "SexTypoFixer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if "Sex" not in X.columns:
            return X
        fixed = X.copy()
        fixed["Sex"] = fixed["Sex"].replace({"Fmale": "Female"})
        unexpected = sorted(set(fixed["Sex"].dropna().astype(str).unique()) - {"Male", "Female"})
        if unexpected:
            raise ValueError(f"unexpected Sex values after typo fix: {unexpected}")
        return fixed


def build_feature_sets(groups: dict, columns: list[str]) -> dict[str, list[str]]:
    """Expand the YAML group map into the four ablation feature sets."""
    assigned: list[str] = []
    for group in GROUP_ORDER:
        if group not in groups:
            raise KeyError(f"missing group {group!r} in feature_groups.yaml")
        assigned.extend(groups[group])

    if len(assigned) != len(set(assigned)):
        duplicates = sorted({column for column in assigned if assigned.count(column) > 1})
        raise ValueError(f"feature(s) assigned to more than one group: {duplicates}")

    missing = sorted(set(columns) - set(assigned))
    extra = sorted(set(assigned) - set(columns))
    if missing or extra:
        raise ValueError(f"feature groups do not match the data: missing={missing}, extra={extra}")

    feature_sets: dict[str, list[str]] = {}
    for name, group_names in FEATURE_SET_SPECS.items():
        columns_for_set: list[str] = []
        for group in group_names:
            columns_for_set.extend(groups[group])
        feature_sets[name] = columns_for_set
    return feature_sets


def effective_feature_count(columns: list[str]) -> int:
    """Count features after the in-pipeline constant drop."""
    return sum(column not in DROP_COLUMNS for column in columns)


def split_feature_types(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Numeric vs string columns from the schema only (no labels involved)."""
    categorical = [
        column for column in X.columns if not pd.api.types.is_numeric_dtype(X[column])
    ]
    numeric = [column for column in X.columns if column not in categorical]
    return numeric, categorical


def build_preprocessor(numeric: list[str], categorical: list[str], scale: bool) -> ColumnTransformer:
    """Impute + encode inside the fold; scale only for models that need it."""
    numeric_steps: list[tuple[str, object]] = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        numeric_steps.append(("scale", StandardScaler()))

    categorical_steps = [
        ("impute", SimpleImputer(strategy="most_frequent")),
        (
            "onehot",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float64),
        ),
    ]

    return ColumnTransformer(
        [
            ("numeric", Pipeline(numeric_steps), numeric),
            ("categorical", Pipeline(categorical_steps), categorical),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def make_estimator(model_name: str) -> object:
    if model_name == "logreg":
        # L2 logistic regression on scaled features. sklearn >= 1.8 deprecates
        # `penalty`; l1_ratio=0.0 is the explicit L2 setting in the new API.
        return LogisticRegression(
            l1_ratio=0.0,
            solver="lbfgs",
            max_iter=5000,
            random_state=SEED,
        )
    if model_name == "random_forest":
        # 150 trees was chosen from a timing benchmark: on 242-row folds it is
        # ~2x faster than 300 with no meaningful stability loss, and n_jobs=1
        # beats parallel fits for data this small.
        return RandomForestClassifier(
            n_estimators=150,
            random_state=SEED,
            n_jobs=1,
        )
    if model_name == "xgboost":
        return XGBClassifier(
            n_estimators=300,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            random_state=SEED,
            n_jobs=1,
            verbosity=0,
        )
    raise ValueError(f"unknown model {model_name!r}")


def build_pipeline(model_name: str, X_subset: pd.DataFrame) -> Pipeline:
    """Full fold-local pipeline: constant drop -> typo fix -> prep -> model."""
    effective = X_subset.drop(
        columns=[column for column in DROP_COLUMNS if column in X_subset.columns]
    )
    numeric, categorical = split_feature_types(effective)
    if not numeric and not categorical:
        raise ValueError("feature set has no usable columns")

    return Pipeline(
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
            ("model", make_estimator(model_name)),
        ]
    )


def run_nested_cv(
    X: pd.DataFrame,
    y: pd.Series,
    feature_sets: dict[str, list[str]],
    model_names: tuple[str, ...] = MODEL_NAMES,
) -> pd.DataFrame:
    """Run repeated stratified 5-fold CV with inner tuning in every outer fold."""
    # One split list for every model and feature set: paired comparisons and
    # no duplicated split generation.
    outer_cv = RepeatedStratifiedKFold(
        n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED
    )
    splits = list(outer_cv.split(X, y))

    fold_frames: list[pd.DataFrame] = []
    combinations = [(name, model) for name in feature_sets for model in model_names]
    total = len(combinations)
    started = time.perf_counter()

    for index, (feature_set, model_name) in enumerate(combinations, start=1):
        combo_started = time.perf_counter()
        columns = feature_sets[feature_set]
        X_subset = X[columns]
        pipeline = build_pipeline(model_name, X_subset)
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

        for split_index, (train_index, test_index) in enumerate(splits):
            search.fit(X_subset.iloc[train_index], y.iloc[train_index])
            probabilities = search.predict_proba(X_subset.iloc[test_index])[:, 1]
            if search.best_estimator_.classes_[1] != 1:
                raise RuntimeError("unexpected class order from predict_proba")

            fold_frames.append(
                pd.DataFrame(
                    {
                        "row_id": X_subset.index[test_index],
                        "repeat": split_index // N_SPLITS,
                        "fold": split_index % N_SPLITS,
                        "model": model_name,
                        "feature_set": feature_set,
                        "y_true": y.iloc[test_index].to_numpy(),
                        "y_prob": probabilities,
                    }
                )
            )

        combo = pd.concat(fold_frames[-N_SPLITS * N_REPEATS :], ignore_index=True)
        combo_auc = _safe_auc(combo["y_true"], combo["y_prob"])
        elapsed = time.perf_counter() - combo_started
        print(
            f"[{index:2d}/{total}] {feature_set:<16} {MODEL_LABELS[model_name]:<13}"
            f" {elapsed:6.1f}s  pooled OOF AUC {combo_auc:.3f}"
            f"  (n_features={effective_feature_count(columns)})",
            flush=True,
        )

    oof = pd.concat(fold_frames, ignore_index=True)
    print(f"\nNested CV finished in {time.perf_counter() - started:.1f}s")
    return oof


def _safe_auc(y_true: pd.Series, y_prob: pd.Series) -> float:
    from sklearn.metrics import roc_auc_score

    if y_true.nunique() < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_prob))
