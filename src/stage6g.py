"""Stage 6g: additional model families for the Set-D nested-CV comparison.

All data-dependent steps (impute, scale, one-hot) stay inside the sklearn
Pipeline and are fitted on the outer training fold only.  Hyperparameters are
tuned by GridSearchCV with 3-fold inner StratifiedKFold (seed 42) on the outer
training rows.  The outer splits are the same repeated stratified 5x5 splits
used by every earlier stage.

The module contains the model registry, the checkpointed nested-CV runner, the
reporting layer (merged OOF metrics, paired comparisons against LogReg with
Holm adjustment using 1,000-draw CIs and 10,000-draw p-values from shared
patient bootstrap draws, an exploratory all-pairs table, secondary paired
Brier comparisons, calibration tables and figures), and the feature-importance
layer (outer-fold permutation importance for five models plus one full-data
EBM global-term fit as a faithfulness reference).
"""

from __future__ import annotations

import argparse
import os
import time
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, ParameterGrid, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from src.cv import (
    DROP_COLUMNS,
    SEED,
    ColumnDropper,
    SexTypoFixer,
    build_preprocessor,
    split_feature_types,
)
from src.stage6_common import (
    FIGURES,
    METRICS,
    REPORTS,
    calibration_slope_intercept,
    check_data_hashes,
    compute_metrics,
    ece,
    ece_bootstrap,
    effective_features,
    ensure_dirs,
    feature_to_domain,
    load_zas,
    nadeau_bengio,
    outer_splits,
    patient_bootstrap_indices,
    print_summary,
    print_table,
    reliability_bins,
    set_d_columns,
    write_csv,
)
from src.stage6d import LABELS as STAGE6D_LABELS
from src.stage6d import bootstrap_all_metrics
from src.stage6d import fit_search as stage6d_fit_search

try:
    from interpret.glassbox import ExplainableBoostingClassifier

    EBM_AVAILABLE = True
    EBM_REASON = ""
except Exception as exc:  # pragma: no cover - depends on the environment
    ExplainableBoostingClassifier = None  # type: ignore[assignment]
    EBM_AVAILABLE = False
    EBM_REASON = f"{type(exc).__name__}: {exc}"

try:
    from catboost import CatBoostClassifier

    CATBOOST_AVAILABLE = True
    CATBOOST_REASON = ""
except Exception as exc:  # pragma: no cover - depends on the environment
    CatBoostClassifier = None  # type: ignore[assignment]
    CATBOOST_AVAILABLE = False
    CATBOOST_REASON = f"{type(exc).__name__}: {exc}"

try:
    from tabpfn import TabPFNClassifier

    TABPFN_AVAILABLE = True
    TABPFN_REASON = ""
except Exception as exc:  # pragma: no cover - depends on the environment
    TabPFNClassifier = None  # type: ignore[assignment]
    TABPFN_AVAILABLE = False
    TABPFN_REASON = f"{type(exc).__name__}: {exc}"


# Models that must be scaled before fitting.  GaussianNB, EBM and CatBoost are
# scale-invariant or tree/boosting based; TabPFN is left unscaled as well.
SCALED_MODELS = ("knn", "mlp", "mlp_v2", "elasticnet")

DEFAULT_MODELS = ("knn", "gnb", "mlp", "mlp_v2", "elasticnet", "ebm")
OPTIONAL_MODELS = ("catboost", "tabpfn")
NEW_MODEL_ORDER = DEFAULT_MODELS + OPTIONAL_MODELS

N_FOLDS = 25
PROGRESS_EVERY = 5
CHECKPOINT_COLUMNS = ("row_id", "repeat", "fold", "y_true", "p", "model")
BOOTSTRAP_DRAWS = 10000
CI_DRAWS = 1000
ACCENT_COLOR = "#C0392B"
MUTED_COLOR = "#5B7A99"

IMPORTANCE_MODELS = ("elasticnet", "knn", "svm", "mlp_v2", "gnb")
IMPORTANCE_REPEATS = 5
IMPORTANCE_TOP_K = 10
SHAP_REFERENCE_MODELS = ("logreg", "random_forest")
GNB_QUALITY_NOTE = (
    "weak model (AUC 0.82, 71% saturated probabilities): "
    "importances explain a poor predictor"
)
MODEL_QUALITY_NOTES = {"gnb": GNB_QUALITY_NOTE}
EBM_FIT_SCOPE = "single fit, not per-fold"
EBM_PARAMS_TEXT = (
    "interactions=0; learning_rate=0.01; outer_bags=4; max_rounds=300; "
    "random_state=42; n_jobs=1"
)
ROOT = REPORTS.parent
README_PATH = ROOT / "README.md"
STAGE6G_START = "<!-- STAGE6G_START -->"
STAGE6G_END = "<!-- STAGE6G_END -->"

STAGE6D_MODEL_ORDER = (
    "logreg",
    "random_forest",
    "xgboost",
    "svm",
    "lightgbm",
    "stack",
)

NEW_MODEL_LABELS = {
    "knn": "kNN",
    "gnb": "GaussianNB",
    "mlp": "MLP spec v1 (early_stopping=True fixed)",
    "mlp_v2": "MLP v2 (early stopping tuned in inner CV)",
    "elasticnet": "Elastic-net LogReg",
    "ebm": "EBM",
    "catboost": "CatBoost",
    "tabpfn": "TabPFN",
}

# Grids are deliberately small: 303 rows, and every outer fold runs its own
# inner 3-fold search.  n_jobs=1 everywhere (CPU/RAM-limited workstation).
PARAM_GRIDS_6G = {
    "knn": {
        "model__n_neighbors": [5, 11, 21],
        "model__weights": ["uniform", "distance"],
    },
    "gnb": {
        "model__var_smoothing": [1e-9, 1e-7, 1e-5],
    },
    "mlp": {
        "model__hidden_layer_sizes": [(16,), (32, 16)],
        "model__alpha": [1e-3, 1e-1],
    },
    # Sensitivity analysis: early stopping is also selected by inner CV.
    "mlp_v2": {
        "model__hidden_layer_sizes": [(16,), (32, 16)],
        "model__alpha": [1e-3, 1e-1],
        "model__early_stopping": [True, False],
    },
    "elasticnet": {
        "model__C": [0.01, 0.1, 1.0, 10.0],
        "model__l1_ratio": [0.2, 0.5, 0.8],
    },
    "ebm": {
        "model__interactions": [0, 5],
        "model__learning_rate": [0.01, 0.05],
    },
    "catboost": {
        "model__depth": [4, 6],
        "model__learning_rate": [0.03, 0.1],
    },
    # TabPFN is a zero-shot pretrained model; there is nothing to tune.
    "tabpfn": {},
}


def _knn_model() -> KNeighborsClassifier:
    """Instance-based baseline: local similarity with no parametric form.

    WHY it is in the paper: it is the classic non-parametric reference for a
    small clinical table, and its probability granularity makes miscalibration
    visible rather than hidden.
    """
    return KNeighborsClassifier(
        n_neighbors=5,
        weights="uniform",
        n_jobs=1,
    )


def _gnb_model() -> GaussianNB:
    """Probabilistic baseline with a strong conditional-independence assumption.

    WHY it is in the paper: GaussianNB is a deliberately simple generative
    classifier.  On correlated clinical features it is expected to be badly
    calibrated; that is a finding about the data, not a bug to hide.
    """
    return GaussianNB(var_smoothing=1e-9)


def _mlp_model() -> MLPClassifier:
    """Small neural baseline for nonlinear additive effects.

    WHY it is in the paper: it tests whether a compact neural net adds anything
    beyond linear models and trees, without pretence of deep learning on 303
    rows.  Early stopping uses validation_fraction=0.15.
    """
    return MLPClassifier(
        hidden_layer_sizes=(16,),
        alpha=1e-3,
        max_iter=2000,
        early_stopping=True,
        validation_fraction=0.15,
        random_state=SEED,
    )


def _mlp_v2_model() -> MLPClassifier:
    """MLP sensitivity analysis: early stopping is tuned, not fixed.

    WHY it is in the paper: the pre-specified v1 MLP fixes
    early_stopping=True and underperforms; v2 lets the inner 3-fold CV choose
    early_stopping (True/False) as well as size and alpha.  Test rows never
    participate in the choice.  The v1 OOF file is kept untouched.
    """
    return MLPClassifier(
        hidden_layer_sizes=(16,),
        alpha=1e-3,
        early_stopping=True,
        max_iter=2000,
        validation_fraction=0.15,
        random_state=SEED,
    )


def _elasticnet_model() -> LogisticRegression:
    """Sparse linear baseline (L1 + L2 shrinkage).

    WHY it is in the paper: it asks whether automatic sparsity helps the linear
    model on Set D.  The newer sklearn API is used: l1_ratio controls the
    elastic-net mix, and penalty is not passed (mirroring src/cv.py).
    """
    return LogisticRegression(
        solver="saga",
        C=1.0,
        l1_ratio=0.5,
        max_iter=10000,
        random_state=SEED,
    )


def _ebm_model():
    """Glass-box boosting: additive shape functions plus optional interactions.

    WHY it is in the paper: EBM offers boosted-tree accuracy with exact global
    term importances, so it is the interpretable boosting contrast to the
    black-box XGBoost/LightGBM models.
    """
    return ExplainableBoostingClassifier(
        random_state=SEED,
        n_jobs=1,
        outer_bags=4,
        max_rounds=300,
        interactions=0,
        learning_rate=0.01,
    )


def _catboost_model():
    """Optional gradient-boosting robustness check (off by default).

    WHY it is optional: CatBoost is another strong tabular booster; it is only
    run behind --with-catboost to keep the default experiment small.
    """
    return CatBoostClassifier(
        iterations=300,
        depth=4,
        learning_rate=0.03,
        thread_count=1,
        random_seed=SEED,
        verbose=0,
        allow_writing_files=False,
    )


def _tabpfn_model():
    """Optional pretrained small-table transformer (off by default).

    WHY it is optional: TabPFN is a zero-shot tabular foundation model.  It
    downloads pretrained weights and may need a license acceptance, so it is
    never run unless --with-tabpfn is given.
    """
    return TabPFNClassifier(device="cpu")


def make_model(name: str):
    """Return the untuned estimator for a Stage-6g model name."""
    if name == "knn":
        return _knn_model()
    if name == "gnb":
        return _gnb_model()
    if name == "mlp":
        return _mlp_model()
    if name == "mlp_v2":
        return _mlp_v2_model()
    if name == "elasticnet":
        return _elasticnet_model()
    if name == "ebm":
        if not EBM_AVAILABLE:
            raise RuntimeError(f"EBM is unavailable: {EBM_REASON}")
        return _ebm_model()
    if name == "catboost":
        if not CATBOOST_AVAILABLE:
            raise RuntimeError(f"CatBoost is unavailable: {CATBOOST_REASON}")
        return _catboost_model()
    if name == "tabpfn":
        if not TABPFN_AVAILABLE:
            raise RuntimeError(f"TabPFN is unavailable: {TABPFN_REASON}")
        return _tabpfn_model()
    raise ValueError(f"unknown model {name!r}")


def make_pipeline(name: str, X_subset: pd.DataFrame) -> Pipeline:
    """Build the fold-local pipeline: drop_constant -> fix_sex -> prep -> model.

    The numeric/categorical split is inferred from the training-frame dtypes
    only; no labels or test rows are involved.  Scaling is enabled only for the
    models that need it (kNN, MLP, elastic-net LogReg).
    """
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
                    scale=name in SCALED_MODELS,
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
    """Tune one Stage-6g model on outer training rows only."""
    search = GridSearchCV(
        make_pipeline(name, X_train),
        PARAM_GRIDS_6G[name] if grid is None else grid,
        scoring="roc_auc",
        cv=StratifiedKFold(
            n_splits=inner_splits, shuffle=True, random_state=SEED
        ),
        refit=True,
        n_jobs=1,
        error_score="raise",
    )
    search.fit(X_train, y_train)
    return search


def nested_oof(
    name: str, X: pd.DataFrame, y: pd.Series, splits
) -> pd.DataFrame:
    """Run the stage6d-style nested OOF loop for one Stage-6g model."""
    rows = []
    total = len(splits)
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
        if (split_index + 1) % PROGRESS_EVERY == 0 or split_index + 1 == total:
            print(f"  [{name}] fold {split_index + 1}/{total} done", flush=True)
    return pd.concat(rows, ignore_index=True)


def pooled_auc(frame: pd.DataFrame) -> float:
    if frame["y_true"].nunique() < 2:
        return float("nan")
    return float(roc_auc_score(frame["y_true"], frame["p"]))


def checkpoint_path(name: str):
    return REPORTS / f"stage6g_oof_{name}.csv"


def write_checkpoint(frame: pd.DataFrame, path) -> None:
    """Write atomically so Ctrl+C cannot leave a half-written checkpoint."""
    temporary = path.parent / (path.name + ".tmp")
    write_csv(frame, temporary)
    os.replace(temporary, path)


def validate_checkpoint(frame: pd.DataFrame, name: str) -> tuple[bool, str]:
    if tuple(frame.columns) != CHECKPOINT_COLUMNS:
        return False, f"columns={list(frame.columns)}"
    if len(frame) != 1515:
        return False, f"{len(frame)} rows (expected 1515)"
    if frame["row_id"].nunique() != 303:
        return (
            False,
            f"{frame['row_id'].nunique()} unique row_ids (expected 303)",
        )
    if set(frame["model"].astype(str)) != {name}:
        return False, f"model values={sorted(frame['model'].astype(str).unique())}"
    if frame["p"].isna().any() or not frame["p"].between(0, 1).all():
        return False, "probabilities missing or outside [0, 1]"
    if frame["y_true"].nunique() < 2:
        return False, "only one outcome class"
    if frame["repeat"].nunique() != 5 or frame["fold"].nunique() != 5:
        return False, "repeat/fold coverage is incomplete"
    if frame.groupby(["repeat", "fold"]).ngroups != N_FOLDS:
        return (
            False,
            f"{frame.groupby(['repeat', 'fold']).ngroups} repeat/fold groups",
        )
    return True, "ok"


def resolve_models(
    text: str,
    with_catboost: bool,
    with_tabpfn: bool,
    skip_ebm: bool,
    parser: argparse.ArgumentParser,
) -> list[str]:
    raw = [part.strip() for part in text.split(",") if part.strip()]
    ordered: list[str] = []
    for name in raw:
        if name not in ordered:
            ordered.append(name)
    unknown = [name for name in ordered if name not in NEW_MODEL_ORDER]
    if unknown:
        parser.error(f"unknown model(s): {', '.join(unknown)}")
    if "catboost" in ordered and not with_catboost:
        parser.error("catboost is optional; pass --with-catboost")
    if "tabpfn" in ordered and not with_tabpfn:
        parser.error("tabpfn is optional; pass --with-tabpfn")
    if with_catboost and "catboost" not in ordered:
        ordered.append("catboost")
    if with_tabpfn and "tabpfn" not in ordered:
        ordered.append("tabpfn")
    if skip_ebm:
        ordered = [name for name in ordered if name != "ebm"]
    if "ebm" in ordered and not EBM_AVAILABLE:
        print(f"[skip] EBM unavailable: {EBM_REASON}", flush=True)
        ordered.remove("ebm")
    if "catboost" in ordered and not CATBOOST_AVAILABLE:
        print(f"[skip] CatBoost unavailable: {CATBOOST_REASON}", flush=True)
        ordered.remove("catboost")
    if "tabpfn" in ordered and not TABPFN_AVAILABLE:
        print(f"[skip] TabPFN unavailable: {TABPFN_REASON}", flush=True)
        ordered.remove("tabpfn")
    if not ordered:
        parser.error("no models selected")
    return ordered


def smoke(models: list[str], X: pd.DataFrame, y: pd.Series, splits) -> None:
    """Time one outer fold per model; write nothing to reports."""
    print("\nStage 6g smoke test: first outer split only; no reports written.")
    train_index, test_index = splits[0]
    estimates: list[tuple[str, float]] = []
    for name in models:
        started = time.perf_counter()
        search = fit_search(X.iloc[train_index], y.iloc[train_index], name)
        p = search.best_estimator_.predict_proba(X.iloc[test_index])[:, 1]
        elapsed = time.perf_counter() - started
        estimate = elapsed * N_FOLDS
        auc = float(roc_auc_score(y.iloc[test_index], p))
        n_candidates = len(ParameterGrid(PARAM_GRIDS_6G[name]))
        estimates.append((name, estimate))
        print(
            f"[smoke] {NEW_MODEL_LABELS[name]:<44} {elapsed:8.1f}s/fold"
            f"  25-fold est {estimate / 60:8.1f} min"
            f"  (candidates={n_candidates}, test AUC={auc:.3f})",
            flush=True,
        )

    print("\nSmoke estimates (fit + predict, inner 3-fold tuning included):")
    for name, estimate in estimates:
        print(f"  {NEW_MODEL_LABELS[name]:<44} {estimate / 60:8.1f} min")
    slowest = max(estimates, key=lambda item: item[1])
    if slowest[1] > 20 * 60:
        print(
            f"\n[wait] {NEW_MODEL_LABELS[slowest[0]]} is estimated at "
            f"{slowest[1] / 60:.1f} min for 25 folds; waiting for your "
            "go-ahead before any full run.",
            flush=True,
        )


def run_models(
    models: list[str],
    X: pd.DataFrame,
    y: pd.Series,
    splits,
    force: bool,
) -> None:
    for name in models:
        path = checkpoint_path(name)
        protected_v1_mlp = name == "mlp" and path.exists()
        if path.exists() and (not force or protected_v1_mlp):
            frame = pd.read_csv(path)
            ok, reason = validate_checkpoint(frame, name)
            if ok:
                reason_note = " (protected v1 checkpoint)" if protected_v1_mlp else ""
                print(
                    f"[skip] {NEW_MODEL_LABELS[name]:<44} checkpoint exists"
                    f"  pooled OOF AUC {pooled_auc(frame):.3f}"
                    f"  ({path.name}){reason_note}",
                    flush=True,
                )
                continue
            if protected_v1_mlp:
                raise RuntimeError(
                    f"protected v1 checkpoint is invalid and will not be "
                    f"overwritten: {path} ({reason})"
                )
            print(
                f"[refit] {name}: invalid checkpoint ({reason})",
                flush=True,
            )

        started = time.perf_counter()
        try:
            frame = nested_oof(name, X, y, splits)
        except Exception as exc:
            if name in OPTIONAL_MODELS:
                print(
                    f"[skip] {NEW_MODEL_LABELS[name]} failed: "
                    f"{type(exc).__name__}: {exc}",
                    flush=True,
                )
                continue
            raise
        write_checkpoint(frame, path)
        elapsed = time.perf_counter() - started
        print(
            f"[done] {NEW_MODEL_LABELS[name]:<44} {elapsed:8.1f}s"
            f"  pooled OOF AUC {pooled_auc(frame):.3f}",
            flush=True,
        )


REPORT_MODEL_ORDER = STAGE6D_MODEL_ORDER + NEW_MODEL_ORDER
REPORT_LABELS = {**STAGE6D_LABELS, **NEW_MODEL_LABELS}


def load_merged_oof() -> tuple[pd.DataFrame, list[str]]:
    """Merge the six Stage-6d models with every available Stage-6g checkpoint.

    Every model must have exactly 1515 rows and 303 unique row_ids, and its
    row_id/repeat/fold/y_true columns must match the LogReg baseline after the
    same row_id/repeat/fold sort used by Stage 6d's paired comparisons.
    """
    stage6d_path = REPORTS / "stage6d_oof.csv"
    if not stage6d_path.exists():
        raise RuntimeError(f"missing baseline OOF file: {stage6d_path}")
    stage6d_oof = pd.read_csv(stage6d_path)
    baseline = (
        stage6d_oof[stage6d_oof["model"] == "logreg"]
        .sort_values(["row_id", "repeat", "fold"])
        .reset_index(drop=True)
    )
    if len(baseline) != 1515 or baseline["row_id"].nunique() != 303:
        raise RuntimeError(
            "LogReg baseline must have 1515 rows and 303 unique row_ids"
        )

    frames: list[pd.DataFrame] = []
    model_order: list[str] = []
    for model in REPORT_MODEL_ORDER:
        if model in STAGE6D_MODEL_ORDER:
            frame = stage6d_oof[stage6d_oof["model"] == model].copy()
            if frame.empty:
                raise RuntimeError(f"Stage 6d OOF is missing model {model}")
        else:
            path = checkpoint_path(model)
            if not path.exists():
                if model in OPTIONAL_MODELS:
                    continue
                raise RuntimeError(f"missing Stage 6g checkpoint: {path}")
            frame = pd.read_csv(path)
            ok, reason = validate_checkpoint(frame, model)
            if not ok:
                raise RuntimeError(f"invalid checkpoint for {model}: {reason}")
        frame = frame[list(CHECKPOINT_COLUMNS)]
        if len(frame) != 1515:
            raise RuntimeError(
                f"{model}: expected 1515 OOF rows, got {len(frame)}"
            )
        if frame["row_id"].nunique() != 303:
            raise RuntimeError(
                f"{model}: expected 303 unique row_ids, got "
                f"{frame['row_id'].nunique()}"
            )
        frame = frame.sort_values(["row_id", "repeat", "fold"]).reset_index(
            drop=True
        )
        for column in ("row_id", "repeat", "fold", "y_true"):
            if not np.array_equal(
                frame[column].to_numpy(), baseline[column].to_numpy()
            ):
                raise RuntimeError(
                    f"{model}: column {column!r} does not align with LogReg"
                )
        frames.append(frame)
        model_order.append(model)
    return pd.concat(frames, ignore_index=True), model_order


def holm_adjust(p_values) -> np.ndarray:
    """Holm step-down adjusted p-values (numpy only; keeps NaN in place)."""
    values = np.asarray(p_values, dtype=float)
    adjusted = np.full(values.shape, np.nan, dtype=float)
    finite = np.flatnonzero(np.isfinite(values))
    if finite.size == 0:
        return adjusted
    order = finite[np.argsort(values[finite], kind="mergesort")]
    total = len(order)
    running = 0.0
    for rank, index in enumerate(order, start=1):
        scaled = (total - rank + 1) * values[index]
        running = max(running, scaled)
        adjusted[index] = min(1.0, running)
    return adjusted


def model_metrics_6g(oof: pd.DataFrame, model_order: list[str]) -> pd.DataFrame:
    """Per-model metrics with 1000-draw patient-bootstrap 95% CIs."""
    rows = []
    for model in model_order:
        frame = oof[oof["model"] == model]
        y = frame["y_true"].to_numpy(dtype=int)
        p = frame["p"].to_numpy(dtype=float)
        ids = frame["row_id"].to_numpy()
        intervals = bootstrap_all_metrics(y, p, ids)
        row = {
            "model": model,
            "model_label": REPORT_LABELS[model],
            "n": len(frame),
            "n_patients": int(frame["row_id"].nunique()),
            "n_events": int(y.sum()),
            "n_normals": int((y == 0).sum()),
            "reliable": not (
                len(frame) < 30 or y.sum() < 30 or (y == 0).sum() < 30
            ),
        }
        for metric in METRICS:
            value, low, high, valid = intervals[metric]
            row[metric] = value
            row[f"{metric}_ci_low"] = low
            row[f"{metric}_ci_high"] = high
            row[f"{metric}_valid_draws"] = valid
        rows.append(row)
    return pd.DataFrame(rows)


def fold_metrics_6g(oof: pd.DataFrame, model_order: list[str]) -> pd.DataFrame:
    rows = []
    for model in model_order:
        frame = oof[oof["model"] == model]
        for split_index in range(N_FOLDS):
            part = frame[
                (frame["repeat"] == split_index // 5)
                & (frame["fold"] == split_index % 5)
            ]
            if len(np.unique(part["y_true"])) < 2:
                continue
            values = compute_metrics(part["y_true"], part["p"])
            rows.append(
                {
                    "model": model,
                    "repeat": split_index // 5,
                    "fold": split_index % 5,
                    **{metric: values[metric] for metric in METRICS},
                }
            )
    return pd.DataFrame(rows)


def aligned_frames(
    oof: pd.DataFrame, model_order: list[str], baseline: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    aligned: dict[str, pd.DataFrame] = {}
    for model in model_order:
        frame = (
            oof[oof["model"] == model]
            .sort_values(["row_id", "repeat", "fold"])
            .reset_index(drop=True)
        )
        if len(frame) != len(baseline) or not np.array_equal(
            frame["row_id"].to_numpy(), baseline["row_id"].to_numpy()
        ):
            raise RuntimeError(f"{model}: OOF rows do not align with LogReg")
        for column in ("repeat", "fold", "y_true"):
            if not np.array_equal(
                frame[column].to_numpy(), baseline[column].to_numpy()
            ):
                raise RuntimeError(
                    f"{model}: column {column!r} does not align with LogReg"
                )
        aligned[model] = frame
    return aligned


def shared_bootstrap_engine(
    aligned: dict[str, pd.DataFrame],
    model_order: list[str],
    baseline: pd.DataFrame,
    n_draws: int = BOOTSTRAP_DRAWS,
    ci_draws: int = CI_DRAWS,
) -> dict:
    """Resample patients once and evaluate every model on the same draws.

    Only valid draws (both outcome classes present) are evaluated.  The first
    ``ci_draws`` draws reproduce ``patient_bootstrap_indices(..., n_boot=1000,
    seed=42)`` and therefore the existing 1,000-draw CIs; all ``n_draws``
    draws are used for the paired two-sided bootstrap p-values.
    """
    y = baseline["y_true"].to_numpy(dtype=int)
    ids = baseline["row_id"].to_numpy()
    p_arrays = {
        model: aligned[model]["p"].to_numpy(dtype=float)
        for model in model_order
    }
    draws = patient_bootstrap_indices(ids, n_boot=n_draws, seed=SEED)
    auc_all: dict[str, list[float]] = {model: [] for model in model_order}
    brier_all: dict[str, list[float]] = {model: [] for model in model_order}
    auc_ci: dict[str, list[float]] = {model: [] for model in model_order}
    brier_ci: dict[str, list[float]] = {model: [] for model in model_order}
    for draw_number, index in enumerate(draws, start=1):
        yy = y[index]
        if len(np.unique(yy)) < 2:
            continue
        in_ci = draw_number <= ci_draws
        for model in model_order:
            pp = p_arrays[model][index]
            auc = float(roc_auc_score(yy, pp))
            brier = float(np.mean((pp - yy) ** 2))
            auc_all[model].append(auc)
            brier_all[model].append(brier)
            if in_ci:
                auc_ci[model].append(auc)
                brier_ci[model].append(brier)
    points = {}
    for model in model_order:
        values = compute_metrics(y, p_arrays[model])
        points[model] = {
            "roc_auc": float(values["roc_auc"]),
            "brier": float(values["brier"]),
        }
    return {
        "n_draws": n_draws,
        "ci_draws": ci_draws,
        "points": points,
        "roc_auc": {
            "all": {
                m: np.asarray(v, dtype=float) for m, v in auc_all.items()
            },
            "ci": {
                m: np.asarray(v, dtype=float) for m, v in auc_ci.items()
            },
        },
        "brier": {
            "all": {
                m: np.asarray(v, dtype=float) for m, v in brier_all.items()
            },
            "ci": {
                m: np.asarray(v, dtype=float) for m, v in brier_ci.items()
            },
        },
    }


def paired_bootstrap_from_engine(
    engine: dict, metric_key: str, model_a: str, model_b: str
) -> dict:
    """Paired difference: 1,000-draw CI and 10,000-draw two-sided p-value."""
    point = (
        engine["points"][model_a][metric_key]
        - engine["points"][model_b][metric_key]
    )
    ci_diff = (
        engine[metric_key]["ci"][model_a] - engine[metric_key]["ci"][model_b]
    )
    if len(ci_diff) == 0:
        low = high = float("nan")
        valid_ci = 0
    else:
        low, high = np.percentile(ci_diff, [2.5, 97.5])
        valid_ci = len(ci_diff)
    all_diff = (
        engine[metric_key]["all"][model_a]
        - engine[metric_key]["all"][model_b]
    )
    n_all = len(all_diff)
    if n_all == 0:
        p_value = float("nan")
    else:
        p_value = float(
            min(
                1.0,
                2.0
                * min(
                    (np.sum(all_diff <= 0) + 1) / (n_all + 1),
                    (np.sum(all_diff >= 0) + 1) / (n_all + 1),
                ),
            )
        )
    return {
        "difference": float(point),
        "ci_low": float(low),
        "ci_high": float(high),
        "valid_draws": int(valid_ci),
        "bootstrap_p": p_value,
        "p_valid_draws": int(n_all),
    }


def p_floor(n_draws: int | float) -> float:
    if not np.isfinite(n_draws) or n_draws <= 0:
        return float("nan")
    return 2.0 / (float(n_draws) + 1.0)


def format_p_value(value: float, n_draws: int | float) -> str:
    if not np.isfinite(value):
        return "NA"
    floor = p_floor(n_draws)
    if np.isfinite(floor) and np.isclose(value, floor, rtol=1e-9, atol=1e-15):
        return f"< {floor:.4f} (floor 2/(n+1))"
    return f"{value:.4g}"


def format_p_column(
    frame: pd.DataFrame, column: str, valid_column: str
) -> pd.Series:
    return pd.Series(
        [
            format_p_value(value, n_draws)
            for value, n_draws in zip(frame[column], frame[valid_column])
        ],
        index=frame.index,
    )


def paired_comparisons_6g(
    aligned: dict[str, pd.DataFrame],
    baseline: pd.DataFrame,
    model_order: list[str],
    engine: dict,
) -> pd.DataFrame:
    """Each model minus LogReg on ROC-AUC, with Holm over all comparisons."""
    n_test = len(baseline) / N_FOLDS
    n_train = len(baseline) - n_test
    rows = []
    for model in model_order:
        if model == "logreg":
            continue
        frame = aligned[model]
        boot = paired_bootstrap_from_engine(engine, "roc_auc", model, "logreg")
        fold_diffs = []
        for split_index in range(N_FOLDS):
            part = frame[
                (frame["repeat"] == split_index // 5)
                & (frame["fold"] == split_index % 5)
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
                "model_label": REPORT_LABELS[model],
                "comparison": f"{REPORT_LABELS[model]} minus LogReg",
                "difference": boot["difference"],
                "ci_low": boot["ci_low"],
                "ci_high": boot["ci_high"],
                "bootstrap_p": boot["bootstrap_p"],
                "bootstrap_p_holm": float("nan"),
                "valid_draws": boot["valid_draws"],
                "p_valid_draws": boot["p_valid_draws"],
                "nb_mean": nb["mean"],
                "nb_t": nb["t"],
                "nb_p": nb["p_value"],
                "verdict": verdict,
                "verdict_holm": "not estimable",
                "note": (
                    "25-fold repeated CV; NB treats folds as resampled units; "
                    "CI 1,000 draws, p 10,000 draws"
                ),
            }
        )
    paired = pd.DataFrame(rows)
    paired["bootstrap_p_holm"] = holm_adjust(paired["bootstrap_p"].to_numpy())
    paired["verdict_holm"] = [
        _verdict_holm(
            difference, ci_low, ci_high, p_holm,
            "higher than LogReg", "lower than LogReg",
        )
        for difference, ci_low, ci_high, p_holm in zip(
            paired["difference"],
            paired["ci_low"],
            paired["ci_high"],
            paired["bootstrap_p_holm"],
        )
    ]
    return paired[
        [
            "model", "model_label", "comparison", "difference", "ci_low",
            "ci_high", "bootstrap_p", "bootstrap_p_holm", "valid_draws",
            "p_valid_draws", "nb_mean", "nb_t", "nb_p", "verdict",
            "verdict_holm", "note",
        ]
    ]


def _verdict_holm(
    difference: float,
    ci_low: float,
    ci_high: float,
    p_holm: float,
    higher_text: str,
    lower_text: str,
) -> str:
    if not (
        np.isfinite(ci_low)
        and np.isfinite(ci_high)
        and np.isfinite(p_holm)
    ):
        return "not estimable"
    excludes_zero = ci_low > 0 or ci_high < 0
    if not (excludes_zero and p_holm < 0.05):
        return "no clear difference"
    return higher_text if difference > 0 else lower_text


def all_pairs_comparisons(
    aligned: dict[str, pd.DataFrame],
    model_order: list[str],
    engine: dict,
) -> pd.DataFrame:
    """Exploratory all-pairs AUC differences with Holm over this table only."""
    aucs = {
        model: float(engine["points"][model]["roc_auc"])
        for model in model_order
    }
    rows = []
    for model_a, model_b in combinations(model_order, 2):
        boot = paired_bootstrap_from_engine(
            engine, "roc_auc", model_a, model_b
        )
        label_a = REPORT_LABELS[model_a]
        label_b = REPORT_LABELS[model_b]
        if not np.isfinite(boot["ci_low"]):
            verdict = "not estimable"
        elif boot["ci_low"] <= 0 <= boot["ci_high"]:
            verdict = "no clear difference"
        elif boot["difference"] > 0:
            verdict = f"{label_a} higher"
        else:
            verdict = f"{label_b} higher"
        rows.append(
            {
                "model_a": model_a,
                "model_a_label": label_a,
                "model_b": model_b,
                "model_b_label": label_b,
                "comparison": f"{label_a} minus {label_b}",
                "auc_a": aucs[model_a],
                "auc_b": aucs[model_b],
                "difference": boot["difference"],
                "ci_low": boot["ci_low"],
                "ci_high": boot["ci_high"],
                "bootstrap_p": boot["bootstrap_p"],
                "bootstrap_p_holm": float("nan"),
                "valid_draws": boot["valid_draws"],
                "p_valid_draws": boot["p_valid_draws"],
                "verdict": verdict,
                "verdict_holm": "not estimable",
                "exploratory": True,
                "note": (
                    "all pairwise comparisons; Holm within this table; "
                    "CI 1,000 draws, p 10,000 draws; exploratory, not "
                    "confirmatory"
                ),
            }
        )
    pairs = pd.DataFrame(rows)
    pairs["bootstrap_p_holm"] = holm_adjust(pairs["bootstrap_p"].to_numpy())
    pairs["verdict_holm"] = [
        _verdict_holm(
            difference, ci_low, ci_high, p_holm,
            f"{model_a_label} higher", f"{model_b_label} higher",
        )
        for difference, ci_low, ci_high, p_holm, model_a_label, model_b_label
        in zip(
            pairs["difference"],
            pairs["ci_low"],
            pairs["ci_high"],
            pairs["bootstrap_p_holm"],
            pairs["model_a_label"],
            pairs["model_b_label"],
        )
    ]
    return pairs[
        [
            "model_a", "model_a_label", "model_b", "model_b_label",
            "comparison", "auc_a", "auc_b", "difference", "ci_low",
            "ci_high", "bootstrap_p", "bootstrap_p_holm", "valid_draws",
            "p_valid_draws", "verdict", "verdict_holm", "exploratory", "note",
        ]
    ]


PAIRED_BRIER_STATUS = "secondary, exploratory (pre-declared)"


def paired_brier_comparisons(
    aligned: dict[str, pd.DataFrame],
    model_order: list[str],
    engine: dict,
) -> pd.DataFrame:
    """Brier(model) minus Brier(LogReg), with 1,000-draw CI and Holm."""
    rows = []
    for model in model_order:
        if model == "logreg":
            continue
        boot = paired_bootstrap_from_engine(engine, "brier", model, "logreg")
        label = REPORT_LABELS[model]
        if not np.isfinite(boot["ci_low"]):
            verdict = "not estimable"
        elif boot["ci_low"] <= 0 <= boot["ci_high"]:
            verdict = "no clear difference"
        elif boot["difference"] > 0:
            verdict = "higher Brier than LogReg"
        else:
            verdict = "lower Brier than LogReg"
        rows.append(
            {
                "model": model,
                "model_label": label,
                "comparison": f"Brier({label}) minus Brier(LogReg)",
                "difference": boot["difference"],
                "ci_low": boot["ci_low"],
                "ci_high": boot["ci_high"],
                "bootstrap_p": boot["bootstrap_p"],
                "bootstrap_p_holm": float("nan"),
                "valid_draws": boot["valid_draws"],
                "p_valid_draws": boot["p_valid_draws"],
                "verdict": verdict,
                "verdict_holm": "not estimable",
                "status": PAIRED_BRIER_STATUS,
                "note": (
                    "Brier(model) minus Brier(LogReg); negative favors model; "
                    "CI 1,000 draws, p 10,000 draws; secondary, exploratory "
                    "(pre-declared)"
                ),
            }
        )
    paired = pd.DataFrame(rows)
    paired["bootstrap_p_holm"] = holm_adjust(paired["bootstrap_p"].to_numpy())
    paired["verdict_holm"] = [
        _verdict_holm(
            difference, ci_low, ci_high, p_holm,
            "higher Brier than LogReg", "lower Brier than LogReg",
        )
        for difference, ci_low, ci_high, p_holm in zip(
            paired["difference"],
            paired["ci_low"],
            paired["ci_high"],
            paired["bootstrap_p_holm"],
        )
    ]
    return paired[
        [
            "model", "model_label", "comparison", "difference", "ci_low",
            "ci_high", "bootstrap_p", "bootstrap_p_holm", "valid_draws",
            "p_valid_draws", "verdict", "verdict_holm", "status", "note",
        ]
    ]


def calibration_outputs(
    aligned: dict[str, pd.DataFrame],
    baseline: pd.DataFrame,
    model_order: list[str],
    metrics: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, float, float]:
    """Calibration table, reliability bins and the prevalence-only reference."""
    metrics_by_model = metrics.set_index("model")
    y_ref = baseline["y_true"].to_numpy(dtype=int)
    prevalence = float(y_ref.mean())
    brier_no_skill = float(prevalence * (1.0 - prevalence))
    calibration_rows = []
    reliability_frames = []
    for model in model_order:
        frame = aligned[model]
        y = frame["y_true"].to_numpy(dtype=int)
        p = frame["p"].to_numpy(dtype=float)
        ids = frame["row_id"].to_numpy()
        slope, intercept = calibration_slope_intercept(y, p)
        ece_point = float(ece(y, p, bins=10, quantile=False))
        _, ece_low, ece_high = ece_bootstrap(
            y, p, ids, bins=10, quantile=False
        )
        saturation_rate = float(np.mean((p < 0.01) | (p > 0.99)))
        model_row = metrics_by_model.loc[model]
        label = REPORT_LABELS[model]
        calibration_rows.append(
            {
                "model": model,
                "model_label": label,
                "n": int(len(frame)),
                "n_patients": int(frame["row_id"].nunique()),
                "n_events": int(y.sum()),
                "prevalence": prevalence,
                "brier_no_skill": brier_no_skill,
                "brier": float(model_row["brier"]),
                "brier_ci_low": float(model_row["brier_ci_low"]),
                "brier_ci_high": float(model_row["brier_ci_high"]),
                "calibration_slope": float(slope),
                "calibration_intercept": float(intercept),
                "ece_10bin": ece_point,
                "ece_10bin_ci_low": float(ece_low),
                "ece_10bin_ci_high": float(ece_high),
                "saturation_rate": saturation_rate,
            }
        )
        bins = reliability_bins(y, p, bins=10)
        for _, row in bins.iterrows():
            reliability_frames.append(
                {
                    "model": model,
                    "model_label": label,
                    **row.to_dict(),
                }
            )
    return (
        pd.DataFrame(calibration_rows),
        pd.DataFrame(reliability_frames),
        prevalence,
        brier_no_skill,
    )


def _wrap_label(label: str, width: int = 30) -> str:
    import textwrap

    return "\n".join(textwrap.wrap(label, width=width))


def _plot_calibration_6g(
    calibration: pd.DataFrame,
    reliability: pd.DataFrame,
    model_order: list[str],
    brier_no_skill: float,
    path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ncols = 4
    rel_rows = max(1, (len(model_order) + ncols - 1) // ncols)
    calibration_by_model = calibration.set_index("model")
    fig = plt.figure(
        figsize=(12.4, rel_rows * 3.0 + 3.25), facecolor="white"
    )
    gs = fig.add_gridspec(
        rel_rows + 1,
        ncols,
        height_ratios=[1.0] * rel_rows + [1.3],
        hspace=0.66,
        wspace=0.28,
        left=0.065,
        right=0.985,
        top=0.91,
        bottom=0.06,
    )
    ticks = [0.0, 0.25, 0.5, 0.75, 1.0]
    for index, model in enumerate(model_order):
        row_index, col_index = divmod(index, ncols)
        ax = fig.add_subplot(gs[row_index, col_index])
        sub = reliability[reliability["model"] == model]
        calibration_row = calibration_by_model.loc[model]
        color = ACCENT_COLOR if model == "logreg" else MUTED_COLOR
        ax.plot(
            [0, 1], [0, 1], color="#9E9E9E", lw=1.0,
            ls=(0, (3, 3)), zorder=1,
        )
        lower = (
            sub["observed_rate"].to_numpy()
            - sub["observed_low"].to_numpy()
        )
        upper = (
            sub["observed_high"].to_numpy()
            - sub["observed_rate"].to_numpy()
        )
        ax.errorbar(
            sub["mean_predicted"],
            sub["observed_rate"],
            yerr=[lower, upper],
            fmt="o-",
            color=color,
            ecolor=color,
            lw=1.25,
            markersize=4.2,
            capsize=2.4,
            elinewidth=1.0,
            zorder=3,
        )
        ax.set_xlim(-0.015, 1.015)
        ax.set_ylim(-0.015, 1.015)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.tick_params(labelsize=8.3, colors="#4A4A4A", length=3)
        ax.grid(color="#ECECEC", lw=0.6, zorder=0)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color("#C8C8C8")
        title = _wrap_label(REPORT_LABELS[model], width=30)
        ax.set_title(
            f"{title}\nBrier {calibration_row['brier']:.3f} · "
            f"ECE {calibration_row['ece_10bin']:.3f} · "
            f"sat {calibration_row['saturation_rate']:.2f}",
            fontsize=8.8,
            loc="left",
            pad=5,
            color="#222222",
        )
        if row_index == rel_rows - 1:
            ax.set_xlabel(
                "Mean predicted probability", fontsize=8.8, labelpad=4
            )
        if col_index == 0:
            ax.set_ylabel("Observed proportion", fontsize=8.8, labelpad=4)

    ax_brier = fig.add_subplot(gs[rel_rows, :])
    order = calibration.sort_values("brier", ascending=True).reset_index(
        drop=True
    )
    y_positions = np.arange(len(order))
    for position, row in order.iterrows():
        color = ACCENT_COLOR if row["model"] == "logreg" else MUTED_COLOR
        left = float(row["brier"] - row["brier_ci_low"])
        right = float(row["brier_ci_high"] - row["brier"])
        ax_brier.errorbar(
            [row["brier"]],
            [position],
            xerr=[[left], [right]],
            fmt="o",
            color=color,
            ecolor=color,
            capsize=2.8,
            markersize=5.0,
            elinewidth=1.15,
            zorder=3,
        )
    ax_brier.set_yticks(y_positions)
    ax_brier.set_yticklabels(order["model_label"], fontsize=8.3)
    ax_brier.set_ylim(len(order) - 0.5, -0.8)
    ax_brier.axvline(
        brier_no_skill, color="#333333", ls="--", lw=1.1, zorder=1
    )
    ax_brier.text(
        brier_no_skill + 0.004,
        -0.62,
        f"No-skill Brier = {brier_no_skill:.3f}",
        fontsize=8.7,
        color="#333333",
        va="top",
        ha="left",
    )
    xmax = max(0.32, float(order["brier_ci_high"].max()) + 0.045)
    ax_brier.set_xlim(0.0, xmax)
    ax_brier.set_xlabel(
        "Brier score (lower is better; 95% patient-bootstrap CI)",
        fontsize=9.2,
        labelpad=4,
    )
    ax_brier.grid(axis="x", color="#ECECEC", lw=0.6, zorder=0)
    ax_brier.set_axisbelow(True)
    for spine in ("top", "right"):
        ax_brier.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax_brier.spines[spine].set_color("#C8C8C8")
    ax_brier.set_title(
        "Brier score by model — dashed line is the prevalence-only "
        "no-skill score",
        fontsize=10,
        loc="left",
        pad=8,
        color="#222222",
    )
    fig.suptitle(
        "Stage 6g calibration — Set D, 25-fold out-of-fold predictions",
        x=0.065,
        y=0.975,
        ha="left",
        fontsize=14,
        fontweight="bold",
        color="#1A1A1A",
    )
    fig.text(
        0.065,
        0.948,
        "Reliability panels: 10 quantile bins of pooled OOF probabilities "
        "(1,515 rows, 303 patients); error bars are Wilson 95% intervals; "
        "dashed diagonal is perfect calibration. ECE uses 10 equal-width bins.",
        ha="left",
        va="top",
        fontsize=9.1,
        color="#555555",
    )
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def _plot_auc_forest_6g(metrics: pd.DataFrame, path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = metrics.sort_values("roc_auc", ascending=False).reset_index(
        drop=True
    )
    fig, ax = plt.subplots(figsize=(10.4, 6.8), facecolor="white")
    fig.subplots_adjust(left=0.27, right=0.975, top=0.84, bottom=0.13)
    logreg_auc = float(
        order.loc[order["model"] == "logreg", "roc_auc"].iloc[0]
    )
    ax.axvline(
        logreg_auc, color=ACCENT_COLOR, ls="--", lw=1.2, alpha=0.85,
        zorder=0,
    )
    xmax_high = float(order["roc_auc_ci_high"].max())
    xmin_low = float(order["roc_auc_ci_low"].min())
    for position, row in order.iterrows():
        color = ACCENT_COLOR if row["model"] == "logreg" else MUTED_COLOR
        left = float(row["roc_auc"] - row["roc_auc_ci_low"])
        right = float(row["roc_auc_ci_high"] - row["roc_auc"])
        ax.errorbar(
            [row["roc_auc"]],
            [position],
            xerr=[[left], [right]],
            fmt="o",
            color=color,
            ecolor=color,
            capsize=3.0,
            markersize=5.6,
            elinewidth=1.4,
            zorder=3,
        )
        ax.text(
            row["roc_auc_ci_high"] + 0.006,
            position,
            f"{row['roc_auc']:.3f}",
            va="center",
            fontsize=8.5,
            color="#3D3D3D",
        )
    ax.text(
        logreg_auc + 0.003,
        -0.85,
        f"LogReg {logreg_auc:.3f}",
        color=ACCENT_COLOR,
        fontsize=9.0,
        ha="left",
        va="bottom",
        fontweight="bold",
    )
    ax.set_yticks(np.arange(len(order)))
    ax.set_yticklabels(order["model_label"], fontsize=9.2)
    ax.set_ylim(len(order) - 0.5, -1.1)
    ax.set_xlim(
        max(0.0, xmin_low - 0.03),
        min(1.035, xmax_high + 0.065),
    )
    ax.grid(axis="x", color="#ECECEC", lw=0.7, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#C8C8C8")
    ax.tick_params(colors="#4A4A4A")
    ax.set_xlabel(
        "ROC-AUC (out-of-fold, 25 repeated 5-fold splits)", fontsize=9.8,
        labelpad=6,
    )
    ax.set_title(
        "Stage 6g out-of-fold ROC-AUC with 95% patient-bootstrap CI",
        loc="left",
        fontsize=13.5,
        fontweight="bold",
        color="#1A1A1A",
        pad=27,
    )
    ax.text(
        0.0,
        1.022,
        "Set D — sorted by point estimate; dashed vertical line marks LogReg. "
        "Intervals are descriptive, not a ranking.",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=9.1,
        color="#555555",
    )
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Step 6: permutation importance and EBM global-term faithfulness reference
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
                f"cannot map transformed feature {name!r} to one original "
                f"feature: {matches}"
            )
        mapping[name] = matches[0]

    mapped = set(mapping.values())
    expected = set(original_features)
    if mapped != expected:
        missing = sorted(expected - mapped)
        extra = sorted(mapped - expected)
        raise RuntimeError(
            f"transformed-feature mapping mismatch: missing={missing}, "
            f"extra={extra}"
        )
    return encoded_names, mapping


def _aggregate_encoded_columns(
    values: np.ndarray,
    encoded_names: list[str],
    mapping: dict[str, str],
    original_features: list[str],
) -> np.ndarray:
    """Sum encoded columns (1-D or 2-D feature x repeat) to features."""
    array = np.asarray(values, dtype=float)
    if array.ndim == 1:
        array = array[:, None]
    if array.shape[0] != len(encoded_names):
        raise RuntimeError(
            f"importance has {array.shape[0]} rows, expected "
            f"{len(encoded_names)} encoded columns"
        )
    position = {feature: index for index, feature in enumerate(original_features)}
    aggregated = np.zeros(
        (len(original_features), array.shape[1]), dtype=float
    )
    for index, name in enumerate(encoded_names):
        aggregated[position[mapping[name]], :] += array[index, :]
    return aggregated


def _fold_permutation_importance(
    name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    original_features: list[str],
) -> np.ndarray:
    """Tune on training rows, then permute encoded outer-test columns."""
    if name == "svm":
        search = stage6d_fit_search(X_train, y_train, "svm")
    else:
        search = fit_search(X_train, y_train, name)
    best = search.best_estimator_
    prep = best.named_steps["prep"]
    encoded_names, mapping = _encoded_feature_mapping(prep, original_features)
    transformed = best[:-1].transform(X_test)
    transformed = np.asarray(transformed, dtype=float)
    if transformed.shape[1] != len(encoded_names):
        raise RuntimeError(
            f"{name}: transformed test has {transformed.shape[1]} columns, "
            f"expected {len(encoded_names)}"
        )
    y_array = np.asarray(y_test, dtype=int)
    if len(np.unique(y_array)) < 2:
        raise RuntimeError(f"{name}: outer test fold has only one class")
    result = permutation_importance(
        best.named_steps["model"],
        transformed,
        y_array,
        scoring="roc_auc",
        n_repeats=IMPORTANCE_REPEATS,
        random_state=SEED,
        n_jobs=1,
    )
    if result.importances.shape != (len(encoded_names), IMPORTANCE_REPEATS):
        raise RuntimeError(
            f"{name}: unexpected permutation importances shape "
            f"{result.importances.shape}"
        )
    aggregated = _aggregate_encoded_columns(
        result.importances, encoded_names, mapping, original_features
    )
    return aggregated.mean(axis=1)


def compute_permutation_importance(
    X: pd.DataFrame, y: pd.Series, splits, original_features: list[str]
) -> dict[str, np.ndarray]:
    """Compute fold-level permutation importance for each selected model."""
    fold_importance: dict[str, np.ndarray] = {}
    for name in IMPORTANCE_MODELS:
        started = time.perf_counter()
        matrix = np.zeros(
            (len(splits), len(original_features)), dtype=float
        )
        for split_index, (train_index, test_index) in enumerate(splits):
            matrix[split_index, :] = _fold_permutation_importance(
                name,
                X.iloc[train_index],
                y.iloc[train_index],
                X.iloc[test_index],
                y.iloc[test_index],
                original_features,
            )
            if (split_index + 1) % PROGRESS_EVERY == 0 or split_index + 1 == len(splits):
                print(
                    f"  [importance:{name}] fold {split_index + 1}/{len(splits)} done",
                    flush=True,
                )
        fold_importance[name] = matrix
        print(
            f"[importance] {REPORT_LABELS[name]:<44} "
            f"{time.perf_counter() - started:8.1f}s",
            flush=True,
        )
    return fold_importance


def build_permutation_importance_table(
    fold_importance: dict[str, np.ndarray], original_features: list[str]
) -> pd.DataFrame:
    """Summarize outer-fold permutation importance per model and feature."""
    domains = feature_to_domain()
    rows = []
    for model in IMPORTANCE_MODELS:
        matrix = fold_importance[model]
        means = matrix.mean(axis=0)
        low, high = np.percentile(matrix, [2.5, 97.5], axis=0)
        order = np.argsort(-means, kind="stable")
        ranks = np.empty(len(original_features), dtype=int)
        ranks[order] = np.arange(1, len(original_features) + 1)
        top10 = np.zeros(len(original_features), dtype=int)
        for fold_values in matrix:
            fold_top = np.argsort(-fold_values, kind="stable")[:IMPORTANCE_TOP_K]
            top10[fold_top] += 1
        label = REPORT_LABELS[model]
        note = MODEL_QUALITY_NOTES.get(model, "")
        for position in order:
            feature = original_features[int(position)]
            rows.append(
                {
                    "model": model,
                    "model_label": label,
                    "feature": feature,
                    "domain": domains[feature],
                    "importance_mean": float(means[position]),
                    "ci_low": float(low[position]),
                    "ci_high": float(high[position]),
                    "rank": int(ranks[position]),
                    "top10_folds": int(top10[position]),
                    "n_folds": int(matrix.shape[0]),
                    "fit_scope": (
                        "25 outer folds; permutation on outer test rows only"
                    ),
                    "model_quality_note": note,
                }
            )
    return pd.DataFrame(rows)


def build_importance_agreement(
    permutation_table: pd.DataFrame, original_features: list[str]
) -> pd.DataFrame:
    """Spearman agreement of permutation ranks with Stage 5b SHAP ranks."""
    shap_path = REPORTS / "stage5b_shap_stability.csv"
    if not shap_path.exists():
        raise RuntimeError(f"missing Stage 5b SHAP table: {shap_path}")
    shap = pd.read_csv(shap_path)
    rows = []
    for model in IMPORTANCE_MODELS:
        subset = (
            permutation_table[permutation_table["model"] == model]
            .set_index("feature")
            .loc[original_features]
        )
        perm_ranks = subset["rank"].to_numpy(dtype=float)
        label = REPORT_LABELS[model]
        note = MODEL_QUALITY_NOTES.get(model, "")
        for reference in SHAP_REFERENCE_MODELS:
            ref_frame = shap[shap["model"] == reference]
            if len(ref_frame) != len(original_features):
                raise RuntimeError(
                    f"Stage 5b SHAP table for {reference} has {len(ref_frame)} "
                    f"rows, expected {len(original_features)}"
                )
            ref_map = (
                ref_frame.set_index("feature")["rank_overall"].astype(float).to_dict()
            )
            missing = [feature for feature in original_features if feature not in ref_map]
            if missing:
                raise RuntimeError(
                    f"Stage 5b SHAP table for {reference} is missing features: {missing}"
                )
            shap_ranks = np.asarray(
                [ref_map[feature] for feature in original_features], dtype=float
            )
            rho = float(spearmanr(perm_ranks, shap_ranks).statistic)
            ref_label = str(ref_frame["model_label"].iloc[0])
            rows.append(
                {
                    "model": model,
                    "model_label": label,
                    "reference_model": reference,
                    "reference_label": ref_label,
                    "comparison": (
                        f"permutation rank vs {ref_label} SHAP rank_overall"
                    ),
                    "spearman": rho if np.isfinite(rho) else float("nan"),
                    "n_features": int(len(original_features)),
                    "model_quality_note": note,
                    "note": (
                        "Spearman between mean permutation importance rank "
                        "(1 = largest mean AUC decrease) and Stage 5b SHAP "
                        "rank_overall (1 = largest mean |SHAP|); descriptive"
                    ),
                }
            )
    return pd.DataFrame(rows)


def build_ebm_global_importance(
    X: pd.DataFrame, y: pd.Series, original_features: list[str]
) -> pd.DataFrame:
    """One full-data EBM fit; exact global term importances as reference."""
    if not EBM_AVAILABLE:
        raise RuntimeError(f"EBM is unavailable: {EBM_REASON}")
    started = time.perf_counter()
    print("[ebm] fitting one full-data EBM (interactions=0, lr=0.01, outer_bags=4, max_rounds=300)", flush=True)
    pipeline = make_pipeline("ebm", X)
    pipeline.fit(X, y)
    ebm = pipeline.named_steps["model"]
    if list(ebm.classes_) != [0, 1]:
        raise RuntimeError(f"unexpected EBM class order: {list(ebm.classes_)}")
    prep = pipeline.named_steps["prep"]
    encoded_names, mapping = _encoded_feature_mapping(prep, original_features)
    term_importances = np.asarray(ebm.term_importances(), dtype=float)
    term_features = [list(term) for term in getattr(ebm, "term_features_", [])]
    if len(term_features) != len(term_importances):
        raise RuntimeError(
            f"EBM has {len(term_features)} terms but "
            f"{len(term_importances)} importances"
        )
    position = {feature: index for index, feature in enumerate(original_features)}
    aggregated = np.zeros(len(original_features), dtype=float)
    for term_index, indices in enumerate(term_features):
        if len(indices) != 1:
            raise RuntimeError(
                f"unexpected EBM interaction term with {len(indices)} features: "
                f"{indices}"
            )
        encoded_index = int(indices[0])
        if not (0 <= encoded_index < len(encoded_names)):
            raise RuntimeError(
                f"EBM term index {encoded_index} outside {len(encoded_names)} "
                "encoded features"
            )
        encoded_name = encoded_names[encoded_index]
        feature = mapping[encoded_name]
        aggregated[position[feature]] += term_importances[term_index]
    order = np.argsort(-aggregated, kind="stable")
    ranks = np.empty(len(original_features), dtype=int)
    ranks[order] = np.arange(1, len(original_features) + 1)
    domains = feature_to_domain()
    rows = []
    for feature_index in order:
        feature = original_features[int(feature_index)]
        rows.append(
            {
                "model": "ebm",
                "model_label": REPORT_LABELS["ebm"],
                "feature": feature,
                "domain": domains[feature],
                "importance": float(aggregated[feature_index]),
                "rank": int(ranks[feature_index]),
                "fit_scope": EBM_FIT_SCOPE,
                "model_quality_note": "",
                "n_rows": int(len(X)),
                "params": EBM_PARAMS_TEXT,
                "note": (
                    "exact global term importances from one full-data fit "
                    "(all rows); one-hot terms summed to original Set-D "
                    "features; descriptive faithfulness reference only, "
                    "not an out-of-fold performance estimate"
                ),
            }
        )
    print(
        f"[ebm] full-data fit done in {time.perf_counter() - started:.1f}s",
        flush=True,
    )
    return pd.DataFrame(rows)


def build_importance_reports(
    X: pd.DataFrame, y: pd.Series, splits
) -> None:
    """Run Step 6: permutation importance and EBM global-term reference."""
    started = time.perf_counter()
    original_features = effective_features()
    if len(original_features) != 54:
        raise RuntimeError(
            f"expected 54 effective Set-D features, got {len(original_features)}"
        )
    if len(splits) != N_FOLDS:
        raise RuntimeError(f"expected {N_FOLDS} outer splits, got {len(splits)}")

    fold_importance = compute_permutation_importance(
        X, y, splits, original_features
    )
    permutation_table = build_permutation_importance_table(
        fold_importance, original_features
    )
    write_csv(
        permutation_table, REPORTS / "stage6g_permutation_importance.csv"
    )
    print(
        f"[importance] wrote stage6g_permutation_importance.csv "
        f"({len(permutation_table)} rows, {len(IMPORTANCE_MODELS)} models x "
        f"{len(original_features)} features)",
        flush=True,
    )

    agreement = build_importance_agreement(
        permutation_table, original_features
    )
    write_csv(agreement, REPORTS / "stage6g_importance_agreement.csv")
    print(
        f"[importance] wrote stage6g_importance_agreement.csv "
        f"({len(agreement)} rows)",
        flush=True,
    )

    ebm_table = build_ebm_global_importance(X, y, original_features)
    write_csv(ebm_table, REPORTS / "stage6g_ebm_global_importance.csv")
    print(
        f"[ebm] wrote stage6g_ebm_global_importance.csv "
        f"({len(ebm_table)} rows; {EBM_FIT_SCOPE})",
        flush=True,
    )

    print_table(
        "Permutation importance agreement vs Stage 5b SHAP rank_overall "
        "(Spearman; 54 features)",
        agreement[
            [
                "model_label", "reference_label", "spearman", "n_features",
                "model_quality_note",
            ]
        ],
    )
    top_rows = []
    for model in IMPORTANCE_MODELS:
        top = permutation_table[permutation_table["model"] == model].head(5)
        for _, row in top.iterrows():
            top_rows.append(
                {
                    "model_label": row["model_label"],
                    "rank": int(row["rank"]),
                    "feature": row["feature"],
                    "importance_mean": row["importance_mean"],
                    "top10_folds": int(row["top10_folds"]),
                }
            )
    print_table(
        "Permutation importance: top 5 features per model (mean AUC decrease)",
        pd.DataFrame(top_rows),
    )
    print_table(
        "EBM global term importances: top 10 features (single fit, not per-fold)",
        ebm_table[
            ["model_label", "rank", "feature", "importance", "fit_scope"]
        ].head(10),
    )
    print(
        f"Importance phase runtime: {time.perf_counter() - started:.1f}s",
        flush=True,
    )


def build_reports() -> None:
    started = time.perf_counter()
    oof, model_order = load_merged_oof()
    write_csv(oof, REPORTS / "stage6g_oof.csv")
    print(
        f"[merge] wrote stage6g_oof.csv with {len(model_order)} models "
        f"({len(oof)} rows): {', '.join(model_order)}",
        flush=True,
    )

    metrics = model_metrics_6g(oof, model_order)
    write_csv(metrics, REPORTS / "stage6g_models.csv")
    print(
        f"[metrics] wrote stage6g_models.csv ({len(metrics)} models)",
        flush=True,
    )

    folds = fold_metrics_6g(oof, model_order)
    write_csv(folds, REPORTS / "stage6g_fold_metrics.csv")
    print(
        f"[metrics] wrote stage6g_fold_metrics.csv ({len(folds)} fold rows)",
        flush=True,
    )

    baseline = (
        oof[oof["model"] == "logreg"]
        .sort_values(["row_id", "repeat", "fold"])
        .reset_index(drop=True)
    )
    aligned = aligned_frames(oof, model_order, baseline)
    print(
        f"[bootstrap] resampling patients: {CI_DRAWS} draws for CIs, "
        f"{BOOTSTRAP_DRAWS} draws for paired p-values, shared across all "
        f"{len(model_order)} models",
        flush=True,
    )
    engine = shared_bootstrap_engine(aligned, model_order, baseline)
    print(
        f"[bootstrap] done ({engine['roc_auc']['all'][model_order[0]].size} "
        "valid draws)",
        flush=True,
    )

    paired = paired_comparisons_6g(aligned, baseline, model_order, engine)
    write_csv(paired, REPORTS / "stage6g_paired.csv")
    print(
        f"[paired] wrote stage6g_paired.csv ({len(paired)} comparisons vs "
        "LogReg)",
        flush=True,
    )

    pairs = all_pairs_comparisons(aligned, model_order, engine)
    write_csv(pairs, REPORTS / "stage6g_paired_all_pairs.csv")
    print(
        f"[paired] wrote stage6g_paired_all_pairs.csv ({len(pairs)} pairs, "
        "exploratory)",
        flush=True,
    )

    paired_brier = paired_brier_comparisons(aligned, model_order, engine)
    write_csv(paired_brier, REPORTS / "stage6g_paired_brier.csv")
    print(
        f"[paired] wrote stage6g_paired_brier.csv ({len(paired_brier)} "
        "comparisons vs LogReg, secondary)",
        flush=True,
    )

    calibration, reliability, prevalence, brier_no_skill = (
        calibration_outputs(aligned, baseline, model_order, metrics)
    )
    write_csv(calibration, REPORTS / "stage6g_calibration.csv")
    write_csv(reliability, REPORTS / "stage6g_reliability.csv")
    print(
        f"[calibration] wrote stage6g_calibration.csv ({len(calibration)} "
        f"models) and stage6g_reliability.csv ({len(reliability)} bin rows); "
        f"no-skill Brier = {brier_no_skill:.6f} from prevalence "
        f"{prevalence:.6f}",
        flush=True,
    )

    _plot_calibration_6g(
        calibration,
        reliability,
        model_order,
        brier_no_skill,
        FIGURES / "stage6g_calibration.png",
    )
    _plot_auc_forest_6g(metrics, FIGURES / "stage6g_auc_forest.png")
    print(
        "[figures] wrote figures/stage6g_calibration.png and "
        "figures/stage6g_auc_forest.png",
        flush=True,
    )

    print_table(
        "Stage 6g model performance (95% patient bootstrap CI)",
        metrics[
            [
                "model_label", "n", "n_patients", "roc_auc",
                "roc_auc_ci_low", "roc_auc_ci_high", "brier",
                "brier_ci_low", "brier_ci_high",
            ]
        ],
    )
    paired_display = paired[
        [
            "model_label", "difference", "ci_low", "ci_high",
            "bootstrap_p", "bootstrap_p_holm", "nb_p", "verdict",
            "verdict_holm",
        ]
    ].copy()
    paired_display["bootstrap_p"] = format_p_column(
        paired, "bootstrap_p", "p_valid_draws"
    )
    print_table(
        "Paired AUC comparisons against LogReg (Holm over this table; "
        "CI 1,000 draws, p 10,000 draws; floor printed as 2/(n+1))",
        paired_display,
    )

    brier_display = paired_brier[
        [
            "model_label", "difference", "ci_low", "ci_high",
            "bootstrap_p", "bootstrap_p_holm", "verdict", "verdict_holm",
            "status",
        ]
    ].copy()
    brier_display["bootstrap_p"] = format_p_column(
        paired_brier, "bootstrap_p", "p_valid_draws"
    )
    print_table(
        "Secondary paired Brier difference vs LogReg (negative favors model; "
        "Holm over this table; status: secondary, exploratory (pre-declared))",
        brier_display,
    )

    print_table(
        "Calibration (pooled OOF; ECE 10 equal-width bins; saturation = "
        "share of p < 0.01 or p > 0.99)",
        calibration[
            [
                "model_label", "brier", "brier_ci_low", "brier_ci_high",
                "calibration_slope", "calibration_intercept",
                "ece_10bin", "ece_10bin_ci_low", "ece_10bin_ci_high",
                "saturation_rate",
            ]
        ],
    )
    print(
        f"No-skill Brier reference (prevalence * (1 - prevalence)) = "
        f"{prevalence:.6f} * (1 - {prevalence:.6f}) = {brier_no_skill:.6f}"
    )

    top3 = metrics.sort_values("roc_auc", ascending=False).head(3)
    top3_names = list(top3["model"])
    round_robin = pairs[
        pairs["model_a"].isin(top3_names) & pairs["model_b"].isin(top3_names)
    ][
        [
            "model_a_label", "model_b_label", "auc_a", "auc_b", "difference",
            "ci_low", "ci_high", "bootstrap_p_holm", "verdict_holm",
        ]
    ]
    print_table(
        "Exploratory all-pairs: top-3 by point-estimate AUC round robin",
        round_robin,
    )

    n_pairs = len(pairs)
    n_pairs_holm = int(
        ((pairs["verdict_holm"] != "no clear difference") & (
            pairs["verdict_holm"] != "not estimable"
        )).sum()
    )
    logreg = metrics[metrics["model"] == "logreg"].iloc[0]
    top = metrics.sort_values("roc_auc", ascending=False).iloc[0]
    n_vs_ci = int(
        ((paired["ci_low"] > 0) | (paired["ci_high"] < 0)).sum()
    )
    n_vs_holm = int(
        (
            (paired["verdict_holm"] != "no clear difference")
            & (paired["verdict_holm"] != "not estimable")
        ).sum()
    )
    n_brier_ci = int(
        (
            (paired_brier["ci_low"] > 0)
            | (paired_brier["ci_high"] < 0)
        ).sum()
    )
    n_brier_holm = int(
        (
            (paired_brier["verdict_holm"] != "no clear difference")
            & (paired_brier["verdict_holm"] != "not estimable")
        ).sum()
    )
    print_summary(
        [
            f"Highest point-estimate AUC is {top['model_label']} at "
            f"{top['roc_auc']:.3f} [{top['roc_auc_ci_low']:.3f}, "
            f"{top['roc_auc_ci_high']:.3f}], but ranking by point estimate "
            "alone is not a comparison.",
            f"LogReg reaches {logreg['roc_auc']:.3f} "
            f"[{logreg['roc_auc_ci_low']:.3f}, "
            f"{logreg['roc_auc_ci_high']:.3f}] on the same 25 folds; against "
            f"LogReg, {n_vs_ci} of {len(paired)} paired AUC CIs exclude zero "
            f"and {n_vs_holm} remain clear after Holm adjustment (1,000-draw "
            "CIs, 10,000-draw p-values).",
            f"Across all {n_pairs} exploratory pairwise AUC comparisons, "
            f"{n_pairs_holm} survive Holm adjustment at 0.05; treat this "
            "table as exploratory, not confirmatory.",
            f"Secondary Brier vs LogReg: {n_brier_ci} of {len(paired_brier)} "
            f"CI exclude zero and {n_brier_holm} remain clear after Holm; "
            f"no-skill Brier = prevalence*(1-prevalence) = "
            f"{brier_no_skill:.4f} from OOF prevalence {prevalence:.4f}.",
            "No model is named a winner where the paired difference interval "
            "contains zero; calibration is descriptive and Brier comparisons "
            "are secondary/exploratory, all on the same outer 5x5 Set-D splits.",
        ]
    )
    print(
        f"Reports phase runtime: {time.perf_counter() - started:.1f}s",
        flush=True,
    )


def _read_report_csv(name: str) -> pd.DataFrame:
    path = REPORTS / name
    if not path.exists():
        raise RuntimeError(f"missing Stage 6g report: {path}")
    return pd.read_csv(path)


def _markdown_table(headers: list[str], rows: list[list[object]]) -> str:
    def cell(value: object) -> str:
        return str(value).replace("|", "\\|").replace("\n", " ")

    lines = [
        "| " + " | ".join(cell(header) for header in headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(cell(value) for value in row) + " |")
    return "\n".join(lines)


def _fmt_ci(point: float, low: float, high: float, digits: int = 3) -> str:
    return (
        f"{float(point):.{digits}f} "
        f"[{float(low):.{digits}f}, {float(high):.{digits}f}]"
    )


def _fmt_plain_p(value: float) -> str:
    if not np.isfinite(value):
        return "NA"
    return f"{float(value):.4g}"


def render_readme_section() -> str:
    """Render the Stage 6g README section; every result is read from CSVs."""
    models = _read_report_csv("stage6g_models.csv")
    paired = _read_report_csv("stage6g_paired.csv")
    pairs = _read_report_csv("stage6g_paired_all_pairs.csv")
    brier = _read_report_csv("stage6g_paired_brier.csv")
    calibration = _read_report_csv("stage6g_calibration.csv")
    reliability = _read_report_csv("stage6g_reliability.csv")
    folds = _read_report_csv("stage6g_fold_metrics.csv")
    permutation = _read_report_csv("stage6g_permutation_importance.csv")
    agreement = _read_report_csv("stage6g_importance_agreement.csv")
    ebm = _read_report_csv("stage6g_ebm_global_importance.csv")
    oof = _read_report_csv("stage6g_oof.csv")

    if models.empty or paired.empty or pairs.empty or brier.empty:
        raise RuntimeError("Stage 6g report tables are unexpectedly empty")
    first = models.iloc[0]
    n_models = int(len(models))
    n_rows = int(first["n"])
    n_patients = int(first["n_patients"])
    n_events = int(first["n_events"])
    n_normals = int(first["n_normals"])
    n_oof = int(len(oof))
    n_folds = int(len(folds) // n_models)
    n_repeats = int(oof["repeat"].nunique())
    folds_per_repeat = int(oof["fold"].nunique())
    n_features = int(permutation["feature"].nunique())
    n_perm_models = int(permutation["model"].nunique())
    n_ebm_features = int(len(ebm))
    prevalence = float(calibration.iloc[0]["prevalence"])
    brier_no_skill = float(calibration.iloc[0]["brier_no_skill"])
    valid_draws = int(paired.iloc[0]["valid_draws"])
    p_draws = int(paired.iloc[0]["p_valid_draws"])
    labels = dict(zip(models["model"], models["model_label"]))
    cal_by_model = calibration.set_index("model")
    models_by_auc = models.sort_values("roc_auc", ascending=False)
    top_model = models_by_auc.iloc[0]
    top3_names = list(models_by_auc.head(3)["model"])

    lines: list[str] = [
        "## Stage 6g - Additional model families (Set D, nested CV)",
        "",
        "Run: `.venv/Scripts/python.exe -m src.stage6g` (helpers: "
        "`--reports-only`, `--importance-only`, `--write-readme`).",
        "",
        "### Protocol",
        "",
        f"- Feature set: Set D across all four domains; {n_features} effective "
        "features after the in-pipeline `Exertional CP` drop (one-hot columns "
        "are aggregated back to the original features for importance). The "
        f"pooled OOF table has {n_rows} rows per model ({n_patients} unique "
        f"patients), {n_events} event rows and {n_normals} normal rows; "
        f"prevalence is {prevalence:.6f}.",
        f"- Outer CV: the same {n_repeats}x{folds_per_repeat} repeated "
        f"stratified splits ({n_folds} outer folds, seed {SEED}); inner 3-fold "
        f"`StratifiedKFold(shuffle=True, random_state={SEED})` with "
        "`GridSearchCV(scoring=\"roc_auc\")` on outer training rows only. "
        "Drop-constant, sex-typo fix, imputation, one-hot encoding and scaling "
        "(for kNN, MLP and Elastic-net) all live inside the sklearn Pipeline; "
        "`n_jobs=1`.",
        f"- Models ({n_models} total): "
        + "; ".join(
            f"{row['model_label']} (`{row['model']}`)"
            for _, row in models.iterrows()
        )
        + ".",
        "- Model selection note: mlp_v2 was added after seeing mlp v1, and both "
        f"are reported side by side: `{labels.get('mlp', 'mlp')}` and "
        f"`{labels.get('mlp_v2', 'mlp_v2')}`.",
        "- Tuning note: inner CV tuned on ROC-AUC, so calibration quality was "
        "not optimised; Brier and calibration tables are descriptive, and the "
        "paired Brier comparisons are labelled secondary, exploratory "
        "(pre-declared).",
        "- Comparison protocol: paired differences use shared patient bootstrap "
        f"draws ({valid_draws:,}-draw percentile CIs; {p_draws:,}-draw p-values "
        f"with floor 2/(n+1) = {p_floor(p_draws):.4f}, displayed as "
        f"`{format_p_value(p_floor(p_draws), p_draws)}`). Holm adjustment is "
        "applied separately within each comparison table. No model is named a "
        "winner when a paired-difference interval contains zero.",
        "",
        "### Pooled out-of-fold performance",
        "",
        _markdown_table(
            [
                "model",
                "ROC-AUC [95% CI]",
                "PR-AUC [95% CI]",
                "Accuracy",
                "Recall",
                "Specificity",
                "F1",
                "Brier [95% CI]",
            ],
            [
                [
                    row["model_label"],
                    _fmt_ci(
                        row["roc_auc"],
                        row["roc_auc_ci_low"],
                        row["roc_auc_ci_high"],
                    ),
                    _fmt_ci(
                        row["pr_auc"],
                        row["pr_auc_ci_low"],
                        row["pr_auc_ci_high"],
                    ),
                    f"{float(row['accuracy']):.3f}",
                    f"{float(row['recall']):.3f}",
                    f"{float(row['specificity']):.3f}",
                    f"{float(row['f1']):.3f}",
                    _fmt_ci(
                        row["brier"],
                        row["brier_ci_low"],
                        row["brier_ci_high"],
                    ),
                ]
                for _, row in models.iterrows()
            ],
        ),
        "",
        f"Highest point-estimate ROC-AUC is {top_model['model_label']} at "
        f"{float(top_model['roc_auc']):.3f} "
        f"[{float(top_model['roc_auc_ci_low']):.3f}, "
        f"{float(top_model['roc_auc_ci_high']):.3f}], but ranking by point "
        "estimate alone is not a comparison; see the paired table below.",
        "",
        "### Paired AUC comparisons vs LogReg",
        "",
        "Each difference is model minus LogReg on identical outer folds. Raw p "
        "is shown with the exact floor wording; the Holm column is adjusted "
        "across this table only, and the Nadeau-Bengio p is included for "
        "reference.",
        "",
        _markdown_table(
            [
                "model",
                "AUC difference [95% CI]",
                "p (raw)",
                "Holm p",
                "Nadeau-Bengio p",
                "verdict after Holm",
            ],
            [
                [
                    row["model_label"],
                    _fmt_ci(row["difference"], row["ci_low"], row["ci_high"]),
                    format_p_value(row["bootstrap_p"], row["p_valid_draws"]),
                    _fmt_plain_p(row["bootstrap_p_holm"]),
                    _fmt_plain_p(row["nb_p"]),
                    row["verdict_holm"],
                ]
                for _, row in paired.iterrows()
            ],
        ),
        "",
    ]
    n_vs_ci = int(
        ((paired["ci_low"] > 0) | (paired["ci_high"] < 0)).sum()
    )
    n_vs_holm = int(
        (
            (paired["verdict_holm"] != "no clear difference")
            & (paired["verdict_holm"] != "not estimable")
        ).sum()
    )
    clear_vs = paired[
        (paired["verdict_holm"] != "no clear difference")
        & (paired["verdict_holm"] != "not estimable")
    ]
    lines.append(
        f"Against LogReg, {n_vs_ci} of {len(paired)} raw paired AUC CIs "
        f"exclude zero and {n_vs_holm} remain clear after Holm adjustment."
    )
    if len(clear_vs):
        lines.append("")
        for _, row in clear_vs.iterrows():
            lines.append(
                f"- {row['model_label']}: {row['verdict_holm']} "
                f"(difference {float(row['difference']):+.3f} "
                f"[{float(row['ci_low']):+.3f}, {float(row['ci_high']):+.3f}], "
                f"Holm p {_fmt_plain_p(row['bootstrap_p_holm'])})."
            )
    else:
        lines.append("No comparison is clear after Holm adjustment.")

    n_pairs_holm = int(
        (
            (pairs["verdict_holm"] != "no clear difference")
            & (pairs["verdict_holm"] != "not estimable")
        ).sum()
    )
    round_robin = pairs[
        pairs["model_a"].isin(top3_names)
        & pairs["model_b"].isin(top3_names)
    ]
    top3_labels = ", ".join(labels[name] for name in top3_names)
    lines.extend(
        [
            "",
            "### Exploratory all-pairs comparisons",
            "",
            f"Across the {len(pairs)} pairwise AUC comparisons over all "
            f"{n_models} models, {n_pairs_holm} survive Holm adjustment at "
            "0.05. This table is exploratory, not confirmatory.",
            "",
            f"Top-3 by point-estimate AUC ({top3_labels}) round robin:",
            "",
            _markdown_table(
                [
                    "pair",
                    "difference [95% CI]",
                    "Holm p",
                    "verdict after Holm",
                ],
                [
                    [
                        f"{row['model_a_label']} minus {row['model_b_label']}",
                        _fmt_ci(
                            row["difference"], row["ci_low"], row["ci_high"]
                        ),
                        _fmt_plain_p(row["bootstrap_p_holm"]),
                        row["verdict_holm"],
                    ]
                    for _, row in round_robin.iterrows()
                ],
            ),
        ]
    )
    top_clear = round_robin[
        (round_robin["verdict_holm"] != "no clear difference")
        & (round_robin["verdict_holm"] != "not estimable")
    ]
    lines.append("")
    if len(top_clear) == 0:
        top3_summary = (
            f"the top-{len(top3_names)} point-estimate round robin has no clear "
            "pair after Holm, so point-estimate ordering is not a decisive "
            "comparison."
        )
        lines.append(
            f"None of the top-{len(top3_names)} point-estimate round-robin "
            "pairs is clear after Holm adjustment; point-estimate ordering is "
            "not a comparison."
        )
    else:
        top3_summary = (
            f"{len(top_clear)} of {len(round_robin)} "
            f"top-{len(top3_names)} round-robin pairs remain clear after Holm "
            "adjustment."
        )
        lines.append(
            f"{len(top_clear)} of {len(round_robin)} "
            f"top-{len(top3_names)} round-robin pairs remain clear after Holm "
            "adjustment: "
            + "; ".join(
                f"{row['model_a_label']} vs {row['model_b_label']}: "
                f"{row['verdict_holm']}"
                for _, row in top_clear.iterrows()
            )
            + "."
        )

    brier_statuses = list(brier["status"].drop_duplicates())
    n_brier_ci = int(
        ((brier["ci_low"] > 0) | (brier["ci_high"] < 0)).sum()
    )
    n_brier_holm = int(
        (
            (brier["verdict_holm"] != "no clear difference")
            & (brier["verdict_holm"] != "not estimable")
        ).sum()
    )
    lines.extend(
        [
            "",
            "### Brier comparisons (secondary, exploratory)",
            "",
            "Status in the CSV: "
            + "; ".join(f"`{status}`" for status in brier_statuses)
            + f". Negative differences favor the model. No-skill Brier = "
            f"prevalence * (1 - prevalence) = {prevalence:.6f} * "
            f"(1 - {prevalence:.6f}) = {brier_no_skill:.6f}.",
            "",
            _markdown_table(
                [
                    "model",
                    "Brier [95% CI]",
                    "difference vs LogReg [95% CI]",
                    "p (raw)",
                    "Holm p",
                    "verdict after Holm",
                ],
                [
                    [
                        row["model_label"],
                        _fmt_ci(
                            cal_by_model.loc[row["model"], "brier"],
                            cal_by_model.loc[row["model"], "brier_ci_low"],
                            cal_by_model.loc[row["model"], "brier_ci_high"],
                        ),
                        _fmt_ci(
                            row["difference"],
                            row["ci_low"],
                            row["ci_high"],
                        ),
                        format_p_value(row["bootstrap_p"], row["p_valid_draws"]),
                        _fmt_plain_p(row["bootstrap_p_holm"]),
                        row["verdict_holm"],
                    ]
                    for _, row in brier.iterrows()
                ],
            ),
            "",
            f"Brier vs LogReg: {n_brier_ci} of {len(brier)} raw CIs exclude "
            f"zero and {n_brier_holm} remain clear after Holm adjustment.",
            "",
            "### Calibration (descriptive)",
            "",
            "Brier, calibration slope/intercept, 10-bin ECE and saturation rate "
            "use pooled OOF probabilities. Saturation rate is the share of OOF "
            "probabilities below 0.01 or above 0.99. Calibration was not an "
            "inner-CV objective; these columns and the reliability bins are "
            "descriptive.",
            "",
            _markdown_table(
                [
                    "model",
                    "Brier [95% CI]",
                    "slope",
                    "intercept",
                    "ECE 10-bin [95% CI]",
                    "saturation rate",
                ],
                [
                    [
                        row["model_label"],
                        _fmt_ci(
                            row["brier"],
                            row["brier_ci_low"],
                            row["brier_ci_high"],
                        ),
                        f"{float(row['calibration_slope']):.3f}",
                        f"{float(row['calibration_intercept']):.3f}",
                        _fmt_ci(
                            row["ece_10bin"],
                            row["ece_10bin_ci_low"],
                            row["ece_10bin_ci_high"],
                        ),
                        f"{float(row['saturation_rate']):.3f}",
                    ]
                    for _, row in calibration.iterrows()
                ],
            ),
            "",
            "Figures: `figures/stage6g_calibration.png` (reliability "
            "curves with the no-skill Brier reference) and "
            "`figures/stage6g_auc_forest.png` (point-estimate AUCs with "
            "95% CIs).",
        ]
    )

    perm_models = list(permutation["model"].drop_duplicates())
    perm_top_rows: list[list[object]] = []
    for model_name in perm_models:
        subset = permutation[permutation["model"] == model_name].sort_values(
            "rank"
        )
        for _, row in subset.head(IMPORTANCE_TOP_K // 2).iterrows():
            perm_top_rows.append(
                [
                    row["model_label"],
                    int(row["rank"]),
                    row["feature"],
                    row["domain"],
                    _fmt_ci(
                        row["importance_mean"],
                        row["ci_low"],
                        row["ci_high"],
                        4,
                    ),
                    int(row["top10_folds"]),
                ]
            )
    perm_notes = (
        permutation[["model_label", "model_quality_note"]]
        .drop_duplicates()
        .loc[lambda frame: frame["model_quality_note"].fillna("") != ""]
    )
    lines.extend(
        [
            "",
            "### Permutation importance (outer folds)",
            "",
            f"Models: {len(perm_models)} ({', '.join(labels[m] for m in perm_models)}). "
            "On each outer fold, the tuned model is fitted on outer training "
            "rows only and `sklearn.inspection.permutation_importance` scores "
            f"outer test rows with `scoring=\"roc_auc\"`, "
            f"`n_repeats={IMPORTANCE_REPEATS}`, `random_state={SEED}` and "
            "`n_jobs=1`. One-hot column decreases are summed back to the "
            f"{n_features} original features. Values are mean ROC-AUC decrease; "
            "intervals are 2.5-97.5 percentiles across the "
            f"{int(permutation['n_folds'].iloc[0])} folds; rank 1 is largest "
            "mean AUC decrease; top-10 folds counts folds where the feature is "
            "in that fold's top 10.",
            "",
            f"Top {IMPORTANCE_TOP_K // 2} features per model:",
            "",
            _markdown_table(
                [
                    "model",
                    "rank",
                    "feature",
                    "domain",
                    "mean AUC decrease [fold interval]",
                    "top-10 folds",
                ],
                perm_top_rows,
            ),
        ]
    )
    if len(perm_notes):
        lines.append("")
        for _, row in perm_notes.iterrows():
            lines.append(
                f"- **{row['model_label']} quality note:** "
                f"{row['model_quality_note']}"
            )
    lines.extend(
        [
            "",
            f"Full {n_features}-feature tables are in "
            "`reports/stage6g_permutation_importance.csv`.",
            "",
            "### Importance agreement with Stage 5b SHAP",
            "",
            "Spearman correlation between each model's permutation importance "
            "rank (1 = largest mean AUC decrease) and Stage 5b SHAP "
            "`rank_overall` from `reports/stage5b_shap_stability.csv` "
            "(1 = largest mean |SHAP|). This is a descriptive rank-agreement "
            "check, not a comparison of model performance.",
            "",
            _markdown_table(
                [
                    "model",
                    "SHAP reference",
                    "Spearman",
                    "features",
                    "quality note",
                ],
                [
                    [
                        row["model_label"],
                        row["reference_label"],
                        f"{float(row['spearman']):.3f}",
                        int(row["n_features"]),
                        row["model_quality_note"]
                        if isinstance(row["model_quality_note"], str)
                        else "",
                    ]
                    for _, row in agreement.iterrows()
                ],
            ),
            "",
            "### EBM global term importances (single fit, not per-fold)",
            "",
            f"One full-data fit on all {int(ebm['n_rows'].iloc[0])} Set-D rows "
            f"with `ExplainableBoostingClassifier` and `{ebm['params'].iloc[0]}`; "
            "there are no per-fold refits. "
            f"`fit_scope` is `{ebm['fit_scope'].iloc[0]}`. Values are exact "
            "global term importances (`avg_weight`) with one-hot terms summed "
            "back to the original features. This is a descriptive faithfulness "
            "reference, not an out-of-fold performance estimate.",
            "",
            _markdown_table(
                ["rank", "feature", "domain", "importance"],
                [
                    [
                        int(row["rank"]),
                        row["feature"],
                        row["domain"],
                        f"{float(row['importance']):.4f}",
                    ]
                    for _, row in ebm.sort_values("rank").head(IMPORTANCE_TOP_K).iterrows()
                ],
            ),
            "",
            "### Outputs",
            "",
            _markdown_table(
                ["file", "contents"],
                [
                    [
                        "`reports/stage6g_oof.csv`",
                        f"{len(oof)} OOF rows ({n_models} models x {n_rows})",
                    ],
                    [
                        "`reports/stage6g_oof_<model>.csv`",
                        "per-model checkpoints; both MLP specs retained "
                        "(`stage6g_oof_mlp.csv` untouched and "
                        "`stage6g_oof_mlp_v2.csv`)",
                    ],
                    [
                        "`reports/stage6g_models.csv`",
                        f"{len(models)} model metric rows with CIs",
                    ],
                    [
                        "`reports/stage6g_fold_metrics.csv`",
                        f"{len(folds)} fold metric rows",
                    ],
                    [
                        "`reports/stage6g_paired.csv`",
                        f"{len(paired)} AUC comparisons vs LogReg with Holm",
                    ],
                    [
                        "`reports/stage6g_paired_all_pairs.csv`",
                        f"{len(pairs)} exploratory all-pairs AUC rows",
                    ],
                    [
                        "`reports/stage6g_paired_brier.csv`",
                        f"{len(brier)} paired Brier comparisons vs LogReg "
                        "(secondary, exploratory)",
                    ],
                    [
                        "`reports/stage6g_calibration.csv`",
                        f"{len(calibration)} calibration summary rows",
                    ],
                    [
                        "`reports/stage6g_reliability.csv`",
                        f"{len(reliability)} reliability-bin rows",
                    ],
                    [
                        "`reports/stage6g_permutation_importance.csv`",
                        f"{len(permutation)} permutation-importance rows",
                    ],
                    [
                        "`reports/stage6g_importance_agreement.csv`",
                        f"{len(agreement)} Spearman agreement rows",
                    ],
                    [
                        "`reports/stage6g_ebm_global_importance.csv`",
                        f"{len(ebm)} EBM global term rows "
                        "(single fit, not per-fold)",
                    ],
                    [
                        "`figures/stage6g_calibration.png`",
                        "calibration/reliability figure",
                    ],
                    [
                        "`figures/stage6g_auc_forest.png`",
                        "ROC-AUC forest figure",
                    ],
                    [
                        "`reports/stage6g_versions.txt`",
                        "resolved dependency versions for Stage 6g",
                    ],
                ],
            ),
            "",
            "### Verification",
            "",
            f"- `check_data_hashes()` runs at the start of `main()`; seed is "
            f"{SEED} throughout and `n_jobs=1`.",
            f"- OOF table: {n_models} x {n_rows} = {n_oof} rows, "
            f"{n_patients} unique patients, finite probabilities in [0, 1]; "
            f"{n_folds} folds per model give {len(folds)} fold rows.",
            f"- Paired tables carry {valid_draws:,} CI draws and {p_draws:,} "
            "p-value draws in every row; raw p-values at the floor are shown as "
            f"`{format_p_value(p_floor(p_draws), p_draws)}`.",
            f"- Importance: {len(permutation)} rows ({n_perm_models} models x "
            f"{n_features} features), {len(agreement)} agreement rows, and "
            f"{n_ebm_features} EBM global term rows with `fit_scope = "
            f"{ebm['fit_scope'].iloc[0]}`.",
            "- `tests/test_stage6g.py` recomputes metrics, paired/Holm values, "
            "calibration, importance agreement and EBM outputs from the CSVs, "
            "and checks LeakGuard plus same-seed determinism.",
            "",
            "### 5-line plain-English summary",
            "",
            f"1. The highest point-estimate ROC-AUC is "
            f"{top_model['model_label']} ({float(top_model['roc_auc']):.3f} "
            f"[{float(top_model['roc_auc_ci_low']):.3f}, "
            f"{float(top_model['roc_auc_ci_high']):.3f}]), but ranking by point "
            "estimate alone is not a comparison.",
            f"2. Against LogReg, {n_vs_ci} of {len(paired)} raw paired AUC CIs "
            f"exclude zero and {n_vs_holm} remain clear after Holm adjustment "
            "(the clear results are listed above); no other model is declared "
            "different when the interval contains zero.",
            f"3. Across all {len(pairs)} exploratory pairwise comparisons, "
            f"{n_pairs_holm} survive Holm adjustment; {top3_summary}",
            f"4. Secondary paired Brier comparisons "
            f"({brier_statuses[0]}) have {n_brier_holm} clear models after "
            f"Holm, and the no-skill Brier reference from OOF prevalence is "
            f"{brier_no_skill:.6f}.",
            "5. mlp_v2 was added after seeing mlp v1 and both are reported; "
            "inner CV tuned on ROC-AUC so calibration was not optimised, "
            "importance is descriptive (GaussianNB's importances explain a "
            "weak predictor), and the EBM term table is a single fit, not "
            "per-fold.",
            "",
            "### Limitations",
            "",
            f"- The cohort has {n_patients} patients and only {n_rows} repeated "
            f"outer-test rows; the {n_folds} folds reuse the same patients, so fold "
            "percentiles and paired intervals describe fold-to-fold variation "
            "rather than a new external sample. External validation is still "
            "required.",
            "- Brier, calibration slope/intercept, ECE and saturation rate were "
            "not tuned; their comparisons are secondary/exploratory. Inner CV "
            "selected hyperparameters on ROC-AUC.",
            "- Permutation importance is computed on encoded columns and summed "
            "back to original features: correlated features can share credit, "
            "and summing one-hot decreases can mask opposite category effects. "
            "It is a predictive attribution, not a causal effect.",
            "- The GaussianNB rows are flagged as a weak model: high AUC rank "
            "agreement with SHAP does not make its probabilities reliable "
            "(saturation is high).",
            "- EBM global term importances come from one full-data fit (single "
            "fit, not per-fold) and are a descriptive faithfulness reference "
            "only; they are not out-of-fold performance evidence.",
            "- mlp_v2 was added after seeing mlp v1; both specifications are "
            "reported to keep the post-hoc sensitivity check transparent, and "
            "no model is named a winner where a paired interval contains zero.",
        ]
    )
    return "\n".join(lines)


def write_readme_section() -> None:
    """Insert or replace the generated Stage 6g section in README.md."""
    section = render_readme_section().strip()
    raw = README_PATH.read_bytes()
    newline = "\r\n" if b"\r\n" in raw else "\n"
    text = raw.decode("utf-8").replace("\r\n", "\n")
    block = f"{STAGE6G_START}\n{section}\n{STAGE6G_END}"
    if STAGE6G_START in text and STAGE6G_END in text:
        before, remainder = text.split(STAGE6G_START, 1)
        _, after = remainder.split(STAGE6G_END, 1)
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
                f"cannot locate {marker!r} in {README_PATH} to insert Stage 6g"
            )
        before = text[:index].rstrip("\n")
        after = text[index:]
        updated = before + "\n\n" + block + "\n\n" + after
        if not updated.endswith("\n"):
            updated += "\n"
    README_PATH.write_bytes(updated.replace("\n", newline).encode("utf-8"))
    print(
        f"[readme] wrote Stage 6g section to {README_PATH} "
        f"({len(section.splitlines())} lines)",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 6g: additional Set-D models with nested CV."
    )
    parser.add_argument(
        "--models",
        default=",".join(DEFAULT_MODELS),
        help="comma-separated model names (default: all Stage-6g models)",
    )
    parser.add_argument("--with-catboost", action="store_true")
    parser.add_argument("--with-tabpfn", action="store_true")
    parser.add_argument("--skip-ebm", action="store_true")
    parser.add_argument(
        "--force",
        action="store_true",
        help="refit and overwrite existing per-model checkpoints",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="time only the first outer split; writes nothing to reports",
    )
    parser.add_argument(
        "--reports-only",
        action="store_true",
        help="skip fitting; merge existing OOF checkpoints and write reports",
    )
    parser.add_argument(
        "--importance-only",
        action="store_true",
        help=(
            "skip model fitting and Step 4/5 reports; run Step 6 permutation "
            "importance and the EBM full-data faithfulness reference only"
        ),
    )
    parser.add_argument(
        "--write-readme",
        action="store_true",
        help="regenerate the Stage 6g README section from the report CSVs",
    )
    args = parser.parse_args()

    ensure_dirs()
    check_data_hashes()
    if args.write_readme:
        write_readme_section()
        return
    models = resolve_models(
        args.models,
        args.with_catboost,
        args.with_tabpfn,
        args.skip_ebm,
        parser,
    )

    X_all, y, _ = load_zas()
    columns = set_d_columns()
    if len(columns) != 55:
        raise RuntimeError(f"expected 55 Set-D columns, got {len(columns)}")
    X = X_all.loc[:, columns]
    y = y.astype(int)
    splits = outer_splits(X, y)
    if len(splits) != N_FOLDS:
        raise RuntimeError(f"expected {N_FOLDS} outer splits, got {len(splits)}")

    print("Stage 6g - additional model families (Set D, nested CV)")
    print(f"Selected models: {', '.join(models)}")
    print(
        f"n={len(X)}, CAD={int(y.sum())}, normal={int((y == 0).sum())}; "
        f"outer 5x5 seed {SEED}; inner 3-fold; n_jobs=1"
    )

    if args.smoke:
        smoke(models, X, y, splits)
        return

    if args.importance_only:
        print(
            "Importance phase: permutation importance models = "
            f"{', '.join(IMPORTANCE_MODELS)}; EBM single full-data fit; "
            f"n_jobs=1; seed {SEED}"
        )
        build_importance_reports(X, y, splits)
        return

    if not args.reports_only:
        run_models(models, X, y, splits, force=args.force)
        print("\nCheckpoints written to reports/stage6g_oof_<model>.csv.", flush=True)
    else:
        print("\n[reports-only] skipping fitting; merging existing checkpoints.", flush=True)

    build_reports()
    if not args.reports_only and set(DEFAULT_MODELS).issubset(set(models)):
        print("\nStep 6: feature importance (outer-fold permutation + EBM full-data fit)", flush=True)
        build_importance_reports(X, y, splits)


if __name__ == "__main__":
    main()
