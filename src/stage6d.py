"""Stage 6d: new models, four-domain stacking, and paired comparisons."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.cv import (
    DROP_COLUMNS,
    MODEL_LABELS,
    PARAM_GRIDS,
    SEED,
    ColumnDropper,
    SexTypoFixer,
    build_preprocessor,
    make_estimator,
    split_feature_types,
)
from src.stage6_common import (
    METRICS,
    REPORTS,
    check_data_hashes,
    compute_metrics,
    ensure_dirs,
    feature_groups,
    load_zas,
    nadeau_bengio,
    outer_splits,
    paired_bootstrap_difference,
    patient_bootstrap_indices,
    print_summary,
    print_table,
    write_csv,
)

try:
    from lightgbm import LGBMClassifier

    LIGHTGBM_AVAILABLE = True
except Exception:  # pragma: no cover - depends on the environment
    LGBMClassifier = None  # type: ignore[assignment]
    LIGHTGBM_AVAILABLE = False

MODEL_ORDER = ("logreg", "random_forest", "xgboost", "svm", "lightgbm", "stack")
LABELS = {
    **MODEL_LABELS,
    "svm": "SVM (RBF)",
    "lightgbm": "LightGBM",
    "stack": "Four-domain stack",
}
DOMAIN_ORDER = ("demographics", "symptoms_exam", "ecg", "lab_echo")

PARAM_GRIDS_STAGE6 = {
    **PARAM_GRIDS,
    "svm": {"model__C": [0.1, 1.0, 10.0], "model__gamma": ["scale", "auto"]},
    "lightgbm": {
        "model__num_leaves": [7, 15],
        "model__learning_rate": [0.05, 0.1],
    },
}


def make_model(name: str):
    if name in ("logreg", "random_forest", "xgboost"):
        return make_estimator(name)
    if name == "svm":
        return SVC(
            kernel="rbf",
            probability=True,
            random_state=SEED,
            C=1.0,
            gamma="scale",
        )
    if name == "lightgbm":
        if not LIGHTGBM_AVAILABLE:
            raise RuntimeError("LightGBM is not installed")
        return LGBMClassifier(
            n_estimators=200,
            min_child_samples=10,
            random_state=SEED,
            n_jobs=1,
            verbosity=-1,
            deterministic=True,
            force_col_wise=True,
        )
    raise ValueError(name)


def make_pipeline(name: str, X_subset: pd.DataFrame) -> Pipeline:
    effective = X_subset.drop(
        columns=[column for column in DROP_COLUMNS if column in X_subset.columns]
    )
    numeric, categorical = split_feature_types(effective)
    return Pipeline(
        [
            ("drop_constant", ColumnDropper()),
            ("fix_sex", SexTypoFixer()),
            (
                "prep",
                build_preprocessor(
                    numeric,
                    categorical,
                    scale=name in ("logreg", "svm"),
                ),
            ),
            ("model", make_model(name)),
        ]
    )


def fit_search(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    name: str,
    inner_splits: int = 3,
    grid: dict | None = None,
) -> GridSearchCV:
    search = GridSearchCV(
        make_pipeline(name, X_train),
        PARAM_GRIDS_STAGE6[name] if grid is None else grid,
        scoring="roc_auc",
        cv=StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=SEED),
        refit=True,
        n_jobs=1,
        error_score="raise",
    )
    search.fit(X_train, y_train)
    return search


def nested_oof(name: str, X: pd.DataFrame, y: pd.Series, splits) -> pd.DataFrame:
    rows = []
    for split_index, (train_index, test_index) in enumerate(splits):
        search = fit_search(X.iloc[train_index], y.iloc[train_index], name)
        p = search.best_estimator_.predict_proba(X.iloc[test_index])[:, 1]
        rows.append(
            pd.DataFrame(
                {
                    "row_id": X.index[test_index],
                    "repeat": split_index // 5,
                    "fold": split_index % 5,
                    "y_true": y.iloc[test_index].to_numpy(),
                    "p": p,
                    "model": name,
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


class DomainStack(BaseEstimator, ClassifierMixin):
    """Four base LogReg models (one per clinical domain) plus a meta LogReg."""

    def __init__(self, groups: dict[str, list[str]], inner_splits: int = 5):
        self.groups = groups
        self.inner_splits = inner_splits

    def _domain_frame(self, X: pd.DataFrame, domain: str) -> pd.DataFrame:
        features = [
            feature
            for feature in self.groups[domain]
            if feature in X.columns and feature not in DROP_COLUMNS
        ]
        return X[features]

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "DomainStack":
        self.domains_ = list(DOMAIN_ORDER)
        self.base_models_: dict[str, Pipeline] = {}
        self.meta_ = LogisticRegression(
            C=1.0, solver="lbfgs", max_iter=5000, random_state=SEED
        )
        meta_features = np.zeros((len(X), len(self.domains_)))
        inner = StratifiedKFold(
            n_splits=self.inner_splits, shuffle=True, random_state=SEED
        )
        for train_positions, valid_positions in inner.split(X, y):
            X_inner = X.iloc[train_positions]
            y_inner = y.iloc[train_positions]
            for column, domain in enumerate(self.domains_):
                frame = self._domain_frame(X_inner, domain)
                search = GridSearchCV(
                    make_pipeline("logreg", frame),
                    {"model__C": [0.01, 0.1, 1.0, 10.0]},
                    scoring="roc_auc",
                    cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED),
                    refit=True,
                    n_jobs=1,
                    error_score="raise",
                )
                search.fit(frame, y_inner)
                validation = self._domain_frame(X.iloc[valid_positions], domain)
                meta_features[valid_positions, column] = search.best_estimator_.predict_proba(
                    validation
                )[:, 1]
        self.meta_.fit(meta_features, y)
        for domain in self.domains_:
            frame = self._domain_frame(X, domain)
            search = GridSearchCV(
                make_pipeline("logreg", frame),
                {"model__C": [0.01, 0.1, 1.0, 10.0]},
                scoring="roc_auc",
                cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED),
                refit=True,
                n_jobs=1,
                error_score="raise",
            )
            search.fit(frame, y)
            self.base_models_[domain] = search.best_estimator_
        self.classes_ = np.asarray([0, 1])
        return self

    def meta_features(self, X: pd.DataFrame) -> np.ndarray:
        columns = []
        for domain in self.domains_:
            frame = self._domain_frame(X, domain)
            columns.append(self.base_models_[domain].predict_proba(frame)[:, 1])
        return np.column_stack(columns)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.meta_.predict_proba(self.meta_features(X))

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def stack_oof(X: pd.DataFrame, y: pd.Series, splits, groups: dict) -> pd.DataFrame:
    rows = []
    for split_index, (train_index, test_index) in enumerate(splits):
        model = DomainStack(groups=groups)
        model.fit(X.iloc[train_index], y.iloc[train_index])
        p = model.predict_proba(X.iloc[test_index])[:, 1]
        rows.append(
            pd.DataFrame(
                {
                    "row_id": X.index[test_index],
                    "repeat": split_index // 5,
                    "fold": split_index % 5,
                    "y_true": y.iloc[test_index].to_numpy(),
                    "p": p,
                    "model": "stack",
                }
            )
        )
        print(f"[stack] fold {split_index + 1}/25 done", flush=True)
    return pd.concat(rows, ignore_index=True)


def bootstrap_all_metrics(
    y: np.ndarray, p: np.ndarray, patient_ids: np.ndarray, n_boot: int = 1000
) -> dict[str, tuple[float, float, float, int]]:
    point = compute_metrics(y, p)
    draws = patient_bootstrap_indices(patient_ids, n_boot=n_boot, seed=SEED)
    values: dict[str, list[float]] = {metric: [] for metric in METRICS}
    for index in draws:
        yy = y[index]
        if len(np.unique(yy)) < 2:
            continue
        pp = p[index]
        result = compute_metrics(yy, pp)
        for metric in METRICS:
            values[metric].append(result[metric])
    output = {}
    for metric in METRICS:
        finite = [value for value in values[metric] if np.isfinite(value)]
        if len(finite) < 100:
            output[metric] = (point[metric], float("nan"), float("nan"), len(finite))
            continue
        low, high = np.percentile(finite, [2.5, 97.5])
        output[metric] = (point[metric], float(low), float(high), len(finite))
    return output


def model_metrics(oof: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model in MODEL_ORDER:
        frame = oof[oof["model"] == model]
        if frame.empty:
            continue
        y = frame["y_true"].to_numpy(dtype=int)
        p = frame["p"].to_numpy(dtype=float)
        ids = frame["row_id"].to_numpy()
        intervals = bootstrap_all_metrics(y, p, ids)
        row = {
            "model": model,
            "model_label": LABELS[model],
            "n": len(frame),
            "n_patients": int(frame["row_id"].nunique()),
            "n_events": int(y.sum()),
            "n_normals": int((y == 0).sum()),
            "reliable": not (len(frame) < 30 or y.sum() < 30 or (y == 0).sum() < 30),
        }
        for metric in METRICS:
            value, low, high, valid = intervals[metric]
            row[metric] = value
            row[f"{metric}_ci_low"] = low
            row[f"{metric}_ci_high"] = high
            row[f"{metric}_valid_draws"] = valid
        rows.append(row)
    return pd.DataFrame(rows)


def paired_comparisons(oof: pd.DataFrame) -> pd.DataFrame:
    rows = []
    baseline = oof[oof["model"] == "logreg"].sort_values(
        ["row_id", "repeat", "fold"]
    ).reset_index(drop=True)
    n_folds = 25
    n_test = len(baseline) / n_folds
    n_train = len(baseline) - n_test
    for model in MODEL_ORDER:
        if model == "logreg":
            continue
        frame = oof[oof["model"] == model].sort_values(
            ["row_id", "repeat", "fold"]
        ).reset_index(drop=True)
        if frame.empty:
            rows.append(
                {
                    "model": model,
                    "model_label": LABELS[model],
                    "comparison": f"{LABELS[model]} minus LogReg",
                    "difference": float("nan"),
                    "ci_low": float("nan"),
                    "ci_high": float("nan"),
                    "bootstrap_p": float("nan"),
                    "valid_draws": 0,
                    "nb_mean": float("nan"),
                    "nb_t": float("nan"),
                    "nb_p": float("nan"),
                    "verdict": "not run",
                    "note": "model unavailable or skipped",
                }
            )
            continue
        if len(frame) != len(baseline) or not np.array_equal(
            frame["row_id"].to_numpy(), baseline["row_id"].to_numpy()
        ):
            raise RuntimeError(f"{model}: OOF rows do not align with LogReg")
        boot = paired_bootstrap_difference(
            frame["y_true"].to_numpy(),
            frame["p"].to_numpy(),
            baseline["p"].to_numpy(),
            frame["row_id"].to_numpy(),
            "roc_auc",
        )
        fold_diffs = []
        for split_index in range(25):
            part = frame[
                (frame["repeat"] == split_index // 5) & (frame["fold"] == split_index % 5)
            ]
            base = baseline[
                (baseline["repeat"] == split_index // 5)
                & (baseline["fold"] == split_index % 5)
            ]
            if len(np.unique(part["y_true"])) < 2:
                continue
            fold_diffs.append(
                compute_metrics(part["y_true"], part["p"])["roc_auc"]
                - compute_metrics(base["y_true"], base["p"])["roc_auc"]
            )
        nb = nadeau_bengio(
            np.asarray(fold_diffs), n_test=n_test, n_train=n_train
        )
        if not np.isfinite(boot["ci_low"]):
            verdict = "not estimable"
        elif boot["ci_low"] <= 0 <= boot["ci_high"]:
            verdict = "no clear difference"
        elif boot["difference"] > 0:
            verdict = "higher than LogReg"
        else:
            verdict = "lower than LogReg"
        rows.append(
            {
                "model": model,
                "model_label": LABELS[model],
                "comparison": f"{LABELS[model]} minus LogReg",
                "difference": boot["difference"],
                "ci_low": boot["ci_low"],
                "ci_high": boot["ci_high"],
                "bootstrap_p": boot["p_value"],
                "valid_draws": boot["valid_draws"],
                "nb_mean": nb["mean"],
                "nb_t": nb["t"],
                "nb_p": nb["p_value"],
                "verdict": verdict,
                "note": "25-fold repeated CV; NB treats folds as resampled units",
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-lightgbm", action="store_true")
    args = parser.parse_args()
    ensure_dirs()
    check_data_hashes()
    started = time.perf_counter()
    X, y, _ = load_zas()
    splits = outer_splits(X, y)
    groups = feature_groups()

    oof_frames = []
    stage2 = pd.read_csv(REPORTS / "oof_predictions.csv")
    for model in ("logreg", "random_forest", "xgboost"):
        part = stage2[(stage2["feature_set"] == "D_all") & (stage2["model"] == model)][
            ["row_id", "repeat", "fold", "y_true", "y_prob", "model"]
        ].rename(columns={"y_prob": "p"})
        if len(part) != 1515:
            raise RuntimeError(f"Stage 2 {model} OOF has {len(part)} rows")
        oof_frames.append(part.assign(model=model))

    for model in ("svm", "lightgbm"):
        if model == "lightgbm" and (args.skip_lightgbm or not LIGHTGBM_AVAILABLE):
            print("[skip] LightGBM unavailable or skipped")
            continue
        print(f"[fit] {LABELS[model]}")
        frame = nested_oof(model, X, y, splits)
        oof_frames.append(frame)
        write_csv(frame, REPORTS / f"stage6d_oof_{model}.csv")

    print("[fit] four-domain stack")
    stack = stack_oof(X, y, splits, groups)
    oof_frames.append(stack)
    write_csv(stack, REPORTS / "stage6d_oof_stack.csv")

    oof = pd.concat(oof_frames, ignore_index=True)
    write_csv(oof, REPORTS / "stage6d_oof.csv")
    metrics = model_metrics(oof)
    write_csv(metrics, REPORTS / "stage6d_models.csv")

    fold_metrics = []
    for model in MODEL_ORDER:
        frame = oof[oof["model"] == model]
        if frame.empty:
            continue
        for split_index in range(25):
            part = frame[
                (frame["repeat"] == split_index // 5) & (frame["fold"] == split_index % 5)
            ]
            if len(np.unique(part["y_true"])) < 2:
                continue
            values = compute_metrics(part["y_true"], part["p"])
            fold_metrics.append(
                {
                    "model": model,
                    "repeat": split_index // 5,
                    "fold": split_index % 5,
                    **{metric: values[metric] for metric in METRICS},
                }
            )
    fold_metrics = pd.DataFrame(fold_metrics)
    write_csv(fold_metrics, REPORTS / "stage6d_fold_metrics.csv")

    paired = paired_comparisons(oof)
    write_csv(paired, REPORTS / "stage6d_paired.csv")

    print_table(
        "Stage 6d model performance (95% patient bootstrap CI)",
        metrics[
            [
                "model_label", "n", "n_patients", "roc_auc", "roc_auc_ci_low",
                "roc_auc_ci_high", "brier", "brier_ci_low", "brier_ci_high",
            ]
        ],
    )
    print_table("Paired AUC comparisons against LogReg", paired)
    best = metrics.sort_values("roc_auc", ascending=False)
    top = best.iloc[0]
    logreg = metrics[metrics["model"] == "logreg"].iloc[0]
    stack_row = paired[paired["model"] == "stack"]
    stack_text = (
        "the stack is not comparable"
        if stack_row.empty or not np.isfinite(float(stack_row.iloc[0]["difference"]))
        else f"the stack differs by {float(stack_row.iloc[0]['difference']):+.3f} AUC with interval containing zero: {bool(stack_row.iloc[0]['ci_low'] <= 0 <= stack_row.iloc[0]['ci_high'])}"
    )
    print_summary(
        [
            f"Highest point-estimate AUC is {top['model_label']} at {top['roc_auc']:.3f} [{top['roc_auc_ci_low']:.3f}, {top['roc_auc_ci_high']:.3f}], but ranking by point estimate alone is not a comparison.",
            f"LogReg reaches {logreg['roc_auc']:.3f} [{logreg['roc_auc_ci_low']:.3f}, {logreg['roc_auc_ci_high']:.3f}] on the same 25 folds.",
            f"Against LogReg, {stack_text}; every verdict is in stage6d_paired.csv.",
            "No model is named the winner where the paired difference interval contains zero; the Nadeau-Bengio test is reported as a second, fold-based check.",
            "All new models use the same outer splits and set D; SVM probabilities come from internal Platt scaling, and LightGBM is reported only if it ran.",
        ]
    )
    print(f"Total runtime: {time.perf_counter() - started:.1f}s")


if __name__ == "__main__":
    main()
