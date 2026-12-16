"""Stage 6b: where the AUC went, chest-pain removal, site ceiling, leakage distance."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from src.cv import (
    INNER_SPLITS,
    MODEL_LABELS,
    PARAM_GRIDS,
    SEED,
    ColumnDropper,
    build_pipeline,
    make_estimator,
)
from src.shared import SharedFeatureBuilder
from src.stage6_common import (
    FIGURES,
    REPORTS,
    bootstrap_metric,
    check_data_hashes,
    compute_metrics,
    ensure_dirs,
    fmt,
    fmt_ci,
    load_hd,
    load_zas,
    outer_splits,
    paired_bootstrap_difference,
    patient_bootstrap_indices,
    print_summary,
    print_table,
    write_csv,
)

SITE_TARGETS = ("cleveland", "hungarian", "switzerland", "va")
SITE_LABELS = {
    "cleveland": "Cleveland",
    "hungarian": "Hungarian",
    "switzerland": "Switzerland",
    "va": "VA",
    "pooled_hd": "Pooled HD",
}
MODELS = ("logreg", "random_forest")
FEATURE_SETS = ("core5", "core4")
# Stage 4 used a local 5-fold inner grid; src.cv.INNER_SPLITS is the Stage 2
# value (3).  External refits must use Stage 4's protocol to be comparable.
STAGE4_INNER_SPLITS = 5


def shared_pipeline(feature_set: str, model_name: str) -> Pipeline:
    include_stt = feature_set.endswith("_stt")
    steps: list[tuple[str, object]] = [
        ("shared", SharedFeatureBuilder(include_stt=include_stt))
    ]
    if feature_set.startswith("core4"):
        steps.append(("drop_cp", ColumnDropper(("typical_cp",))))
    steps.append(("impute", SimpleImputer(strategy="median")))
    if model_name == "logreg":
        steps.append(("scale", StandardScaler()))
    steps.append(("model", make_estimator(model_name)))
    return Pipeline(steps)


def fit_search(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    feature_set: str,
    model_name: str,
    inner_splits: int = INNER_SPLITS,
) -> GridSearchCV:
    search = GridSearchCV(
        shared_pipeline(feature_set, model_name),
        PARAM_GRIDS[model_name],
        scoring="roc_auc",
        cv=StratifiedKFold(
            n_splits=inner_splits, shuffle=True, random_state=SEED
        ),
        refit=True,
        n_jobs=1,
        error_score="raise",
    )
    search.fit(X_train, y_train)
    if list(search.best_estimator_.classes_) != [0, 1]:
        raise RuntimeError("unexpected class order")
    return search


def nested_shared_oof(
    X: pd.DataFrame,
    y: pd.Series,
    feature_set: str,
    model_name: str,
    splits: list[tuple[np.ndarray, np.ndarray]],
) -> pd.DataFrame:
    rows = []
    for split_index, (train_index, test_index) in enumerate(splits):
        search = fit_search(X.iloc[train_index], y.iloc[train_index], feature_set, model_name)
        p = search.best_estimator_.predict_proba(X.iloc[test_index])[:, 1]
        rows.append(
            pd.DataFrame(
                {
                    "row_id": X.index[test_index],
                    "repeat": split_index // 5,
                    "fold": split_index % 5,
                    "y_true": y.iloc[test_index].to_numpy(),
                    "p": p,
                    "feature_set": feature_set,
                    "model": model_name,
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def external_predictions(
    X_zas: pd.DataFrame,
    y_zas: pd.Series,
    X_hd: pd.DataFrame,
    y_hd: pd.Series,
    site_hd: pd.Series,
    feature_set: str,
    model_name: str,
    experiment: str,
) -> dict[str, pd.DataFrame]:
    result: dict[str, pd.DataFrame] = {}
    if experiment == "A":
        search = fit_search(
            X_zas, y_zas, feature_set, model_name, inner_splits=STAGE4_INNER_SPLITS
        )
        model = search.best_estimator_
        for target in SITE_TARGETS:
            mask = site_hd == target
            result[target] = pd.DataFrame(
                {
                    "row_id": X_hd.index[mask],
                    "site": target,
                    "y_true": y_hd[mask].to_numpy(),
                    "p": model.predict_proba(X_hd.loc[mask])[:, 1],
                }
            )
        result["pooled_hd"] = pd.DataFrame(
            {
                "row_id": X_hd.index,
                "site": site_hd.to_numpy(),
                "y_true": y_hd.to_numpy(),
                "p": model.predict_proba(X_hd)[:, 1],
            }
        )
    elif experiment == "B":
        for target in SITE_TARGETS:
            train_mask = site_hd != target
            test_mask = site_hd == target
            search = fit_search(
                X_hd.loc[train_mask],
                y_hd.loc[train_mask],
                feature_set,
                model_name,
                inner_splits=STAGE4_INNER_SPLITS,
            )
            result[target] = pd.DataFrame(
                {
                    "row_id": X_hd.index[test_mask],
                    "site": target,
                    "y_true": y_hd[test_mask].to_numpy(),
                    "p": search.best_estimator_.predict_proba(X_hd.loc[test_mask])[:, 1],
                }
            )
    else:
        raise ValueError(experiment)
    return result


def metrics_row(
    frame: pd.DataFrame, label: str, experiment: str, feature_set: str, model: str
) -> dict:
    y = frame["y_true"].to_numpy(dtype=int)
    p = frame["p"].to_numpy(dtype=float)
    point = compute_metrics(y, p)
    auc, low, high, valid = bootstrap_metric(y, p, frame["row_id"].to_numpy(), "roc_auc")
    return {
        "experiment": experiment,
        "feature_set": feature_set,
        "model": model,
        "target": label,
        "n": len(frame),
        "n_events": int(y.sum()),
        "n_normals": int((y == 0).sum()),
        "roc_auc": auc,
        "auc_ci_low": low,
        "auc_ci_high": high,
        "auc_valid_draws": valid,
        "reliable": not (len(frame) < 30 or int(y.sum()) < 30 or int((y == 0).sum()) < 30),
    }


def load_stage2_auc(feature_set: str, model: str) -> dict:
    frame = pd.read_csv(REPORTS / "stage2_results.csv")
    row = frame[
        (frame["feature_set"] == feature_set)
        & (frame["model"] == model)
        & (frame["metric"] == "roc_auc")
    ].iloc[0]
    return {
        "value": float(row["value"]),
        "ci_low": float(row["ci_low"]),
        "ci_high": float(row["ci_high"]),
    }


def _cohort_shift_interval(
    internal: pd.DataFrame, external: pd.DataFrame, n_boot: int = 1000
) -> tuple[float, float, int]:
    """Resample the two cohorts independently, then difference the AUCs."""
    int_y = internal["y_true"].to_numpy(dtype=int)
    int_p = internal["p"].to_numpy(dtype=float)
    ext_y = external["y_true"].to_numpy(dtype=int)
    ext_p = external["p"].to_numpy(dtype=float)
    draws_int = patient_bootstrap_indices(internal["row_id"].to_numpy(), n_boot=n_boot, seed=SEED)
    draws_ext = patient_bootstrap_indices(external["row_id"].to_numpy(), n_boot=n_boot, seed=SEED + 1)
    internal_boot: list[float] = []
    external_boot: list[float] = []
    for index in draws_int:
        if len(np.unique(int_y[index])) == 2:
            internal_boot.append(compute_metrics(int_y[index], int_p[index])["roc_auc"])
    for index in draws_ext:
        if len(np.unique(ext_y[index])) == 2:
            external_boot.append(compute_metrics(ext_y[index], ext_p[index])["roc_auc"])
    n = min(len(internal_boot), len(external_boot))
    if n < 100:
        return float("nan"), float("nan"), n
    diffs = np.asarray(external_boot[:n]) - np.asarray(internal_boot[:n])
    low, high = np.percentile(diffs, [2.5, 97.5])
    return float(low), float(high), n


def build_decomposition(
    internal: pd.DataFrame, external_metrics: pd.DataFrame
) -> pd.DataFrame:
    full_oof = pd.read_csv(REPORTS / "oof_predictions.csv")
    rows = []
    for feature_set in ("core5", "core5_stt"):
        for model in MODELS:
            full = load_stage2_auc("D_all", model)
            core = internal[
                (internal["model"] == model) & (internal["feature_set"] == feature_set)
            ]
            core_auc = bootstrap_metric(
                core["y_true"].to_numpy(),
                core["p"].to_numpy(),
                core["row_id"].to_numpy(),
                "roc_auc",
            )
            ext = external_metrics[
                (external_metrics["experiment"] == "A")
                & (external_metrics["feature_set"] == feature_set)
                & (external_metrics["model"] == model)
                & (external_metrics["target"] == "pooled_hd")
            ].iloc[0]
            stage4 = pd.read_csv(REPORTS / "stage4_results.csv")
            stage4_row = stage4[
                (stage4["experiment"] == "A")
                & (stage4["feature_set"] == feature_set)
                & (stage4["model"] == model)
                & (stage4["target"] == "pooled_hd")
            ].iloc[0]
            if not np.isclose(float(stage4_row["roc_auc"]), float(ext["roc_auc"]), atol=1e-6):
                raise RuntimeError(
                    f"external AUC mismatch for {feature_set}/{model}: "
                    f"new {ext['roc_auc']} vs stage4 {stage4_row['roc_auc']}"
                )
            full_rows = full_oof[
                (full_oof["feature_set"] == "D_all") & (full_oof["model"] == model)
            ][["row_id", "repeat", "fold", "y_true", "y_prob"]].sort_values(
                ["row_id", "repeat", "fold"]
            )
            core_rows = core[["row_id", "repeat", "fold", "y_true", "p"]].sort_values(
                ["row_id", "repeat", "fold"]
            )
            if len(full_rows) != len(core_rows) or not np.array_equal(
                full_rows["row_id"].to_numpy(), core_rows["row_id"].to_numpy()
            ):
                raise RuntimeError("full and core OOF rows do not align")
            paired = paired_bootstrap_difference(
                core_rows["y_true"].to_numpy(),
                core_rows["p"].to_numpy(),
                full_rows["y_prob"].to_numpy(),
                core_rows["row_id"].to_numpy(),
                "roc_auc",
            )
            rows.append(
                {
                    "model": model,
                    "model_label": MODEL_LABELS[model],
                    "feature_set": feature_set,
                    "full_internal_auc": full["value"],
                    "full_internal_low": full["ci_low"],
                    "full_internal_high": full["ci_high"],
                    "core_internal_auc": core_auc[0],
                    "core_internal_low": core_auc[1],
                    "core_internal_high": core_auc[2],
                    "core_external_auc": float(ext["roc_auc"]),
                    "core_external_low": float(ext["auc_ci_low"]),
                    "core_external_high": float(ext["auc_ci_high"]),
                    "feature_loss": paired["difference"],
                    "feature_loss_low": paired["ci_low"],
                    "feature_loss_high": paired["ci_high"],
                    "shift_loss": float(ext["roc_auc"]) - core_auc[0],
                    "_internal_frame": core[["row_id", "y_true", "p"]],
                }
            )
    table = pd.DataFrame(rows)
    table["shift_loss_low"] = float("nan")
    table["shift_loss_high"] = float("nan")
    table["shift_valid_draws"] = 0
    return table


def attach_shift_intervals(
    table: pd.DataFrame, external_rows: dict[tuple[str, str], pd.DataFrame]
) -> pd.DataFrame:
    table = table.copy()
    for index, row in table.iterrows():
        internal = row["_internal_frame"]
        external = external_rows[(row["feature_set"], row["model"])]
        low, high, valid = _cohort_shift_interval(internal, external)
        table.at[index, "shift_loss_low"] = low
        table.at[index, "shift_loss_high"] = high
        table.at[index, "shift_valid_draws"] = valid
    return table.drop(columns=["_internal_frame"])


def plot_decomposition(table: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), sharey=True)
    labels = ["Full internal\n(set D)", "core internal", "core external\n(pooled HD)"]
    styles = {"core5": "-", "core5_stt": "--"}
    for axis, model in zip(axes, MODELS):
        for feature_set in ("core5", "core5_stt"):
            row = table[
                (table["model"] == model) & (table["feature_set"] == feature_set)
            ].iloc[0]
            values = [
                row["full_internal_auc"],
                row["core_internal_auc"],
                row["core_external_auc"],
            ]
            lows = [
                row["full_internal_low"],
                row["core_internal_low"],
                row["core_external_low"],
            ]
            highs = [
                row["full_internal_high"],
                row["core_internal_high"],
                row["core_external_high"],
            ]
            x = np.arange(len(values))
            colour = "#222222" if feature_set == "core5" else "#2E86AB"
            axis.errorbar(
                x,
                values,
                yerr=[
                    np.asarray(values) - np.asarray(lows),
                    np.asarray(highs) - np.asarray(values),
                ],
                fmt="o" + styles[feature_set],
                color=colour,
                capsize=4,
                markersize=6,
                label="core5" if feature_set == "core5" else "core5+STT",
            )
            for index, value in enumerate(values):
                axis.text(index + 0.06, value, f"{value:.3f}", va="center", fontsize=7.5)
        axis.set_xticks(np.arange(3))
        axis.set_xticklabels(labels, fontsize=8)
        axis.set_title(MODEL_LABELS[model], fontsize=10)
        axis.set_ylim(0.55, 1.0)
        axis.grid(axis="y", alpha=0.25)
        axis.legend(frameon=False, fontsize=7.5, loc="lower left")
    axes[0].set_ylabel("ROC-AUC")
    fig.suptitle("Where the AUC went: feature loss and population shift", fontsize=12)
    fig.text(
        0.01,
        0.01,
        "Internal estimates use nested CV on ZAS; external estimates use Stage 4 experiment A on pooled HD. "
        "Error bars are 95% patient bootstrap intervals.",
        fontsize=7.5,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def build_core4(
    X_zas, y_zas, X_hd, y_hd, site_hd
) -> tuple[pd.DataFrame, list[dict], dict[tuple[str, str, str], dict[str, pd.DataFrame]]]:
    all_predictions: dict[tuple[str, str, str], dict[str, pd.DataFrame]] = {}
    records = []
    for experiment in ("A", "B"):
        for feature_set in FEATURE_SETS:
            for model in MODELS:
                predictions = external_predictions(
                    X_zas, y_zas, X_hd, y_hd, site_hd, feature_set, model, experiment
                )
                all_predictions[(experiment, feature_set, model)] = predictions
                for target, frame in predictions.items():
                    records.append(
                        metrics_row(frame, target, experiment, feature_set, model)
                    )
                print(f"[core4] {experiment} {feature_set:<6} {model:<13} done", flush=True)
    results = pd.DataFrame(records)
    deltas = []
    for experiment in ("A", "B"):
        for model in MODELS:
            for target in SITE_TARGETS:
                base = all_predictions[(experiment, "core5", model)][target]
                variant = all_predictions[(experiment, "core4", model)][target]
                if not base["row_id"].equals(variant["row_id"]):
                    raise RuntimeError("core4 pairing lost row order")
                paired = paired_bootstrap_difference(
                    base["y_true"].to_numpy(),
                    variant["p"].to_numpy(),
                    base["p"].to_numpy(),
                    base["row_id"].to_numpy(),
                    "roc_auc",
                )
                deltas.append(
                    {
                        "experiment": experiment,
                        "feature_set": "core4",
                        "model": model,
                        "target": target,
                        "delta_auc": paired["difference"],
                        "delta_low": paired["ci_low"],
                        "delta_high": paired["ci_high"],
                        "valid_draws": paired["valid_draws"],
                    }
                )
    return results, deltas, all_predictions


def build_ceiling(X_zas, y_zas, X_hd, y_hd, site_hd) -> pd.DataFrame:
    zas_predictions = external_predictions(
        X_zas, y_zas, X_hd, y_hd, site_hd, "core5", "logreg", "A"
    )
    records = []
    for site in SITE_TARGETS:
        mask = site_hd == site
        X_site = X_hd.loc[mask]
        y_site = y_hd.loc[mask]
        counts = y_site.value_counts()
        if len(counts) < 2 or counts.min() < 2:
            records.append(
                {
                    "site": site,
                    "n": len(y_site),
                    "n_events": int(y_site.sum()),
                    "n_normals": int((y_site == 0).sum()),
                    "site_cv_auc": float("nan"),
                    "site_cv_low": float("nan"),
                    "site_cv_high": float("nan"),
                    "zas_auc": float("nan"),
                    "zas_low": float("nan"),
                    "zas_high": float("nan"),
                    "difference": float("nan"),
                    "difference_low": float("nan"),
                    "difference_high": float("nan"),
                    "reliable": False,
                    "note": "single class or fewer than two per class",
                }
            )
            continue
        inner = min(3, int(counts.min()))
        cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
        rows = []
        for split_index, (train_index, test_index) in enumerate(cv.split(X_site, y_site)):
            if len(np.unique(y_site.iloc[test_index])) < 2:
                continue
            try:
                search = fit_search(
                    X_site.iloc[train_index],
                    y_site.iloc[train_index],
                    "core5",
                    "logreg",
                    inner_splits=inner,
                )
            except Exception as exc:
                print(f"[ceiling] {site} fold {split_index} skipped: {exc}")
                continue
            p = search.best_estimator_.predict_proba(X_site.iloc[test_index])[:, 1]
            rows.append(
                pd.DataFrame(
                    {
                        "row_id": X_site.index[test_index],
                        "repeat": split_index // 5,
                        "fold": split_index % 5,
                        "y_true": y_site.iloc[test_index].to_numpy(),
                        "p": p,
                    }
                )
            )
        if not rows:
            records.append(
                {
                    "site": site,
                    "n": len(y_site),
                    "n_events": int(y_site.sum()),
                    "n_normals": int((y_site == 0).sum()),
                    "site_cv_auc": float("nan"),
                    "site_cv_low": float("nan"),
                    "site_cv_high": float("nan"),
                    "zas_auc": float("nan"),
                    "zas_low": float("nan"),
                    "zas_high": float("nan"),
                    "difference": float("nan"),
                    "difference_low": float("nan"),
                    "difference_high": float("nan"),
                    "reliable": False,
                    "note": "no estimable site fold",
                }
            )
            continue
        site_oof = pd.concat(rows, ignore_index=True)
        patient = (
            site_oof.groupby("row_id", as_index=False)
            .agg(y=("y_true", "first"), p=("p", "mean"))
            .sort_values("row_id")
        )
        zas = (
            zas_predictions[site][["row_id", "y_true", "p"]]
            .sort_values("row_id")
            .reset_index(drop=True)
        )
        if len(patient) != len(zas) or not np.array_equal(
            patient["y"].to_numpy(), zas["y_true"].to_numpy()
        ):
            raise RuntimeError(f"{site}: site and ZAS prediction rows do not align")
        site_auc = bootstrap_metric(
            patient["y"].to_numpy(), patient["p"].to_numpy(), patient["row_id"].to_numpy(), "roc_auc"
        )
        zas_auc = bootstrap_metric(
            zas["y_true"].to_numpy(), zas["p"].to_numpy(), zas["row_id"].to_numpy(), "roc_auc"
        )
        diff = paired_bootstrap_difference(
            patient["y"].to_numpy(),
            patient["p"].to_numpy(),
            zas["p"].to_numpy(),
            patient["row_id"].to_numpy(),
            "roc_auc",
        )
        reliable = not (
            len(patient) < 30
            or int(patient["y"].sum()) < 30
            or int((patient["y"] == 0).sum()) < 30
        )
        records.append(
            {
                "site": site,
                "n": len(patient),
                "n_events": int(patient["y"].sum()),
                "n_normals": int((patient["y"] == 0).sum()),
                "site_cv_auc": site_auc[0],
                "site_cv_low": site_auc[1],
                "site_cv_high": site_auc[2],
                "zas_auc": zas_auc[0],
                "zas_low": zas_auc[1],
                "zas_high": zas_auc[2],
                "difference": diff["difference"],
                "difference_low": diff["ci_low"],
                "difference_high": diff["ci_high"],
                "reliable": reliable,
                "note": "" if reliable else "fewer than 30 patients or fewer than 30 in a class",
            }
        )
    return pd.DataFrame(records)


def _nn_distance(train: np.ndarray, test: np.ndarray) -> np.ndarray:
    neighbours = NearestNeighbors(n_neighbors=1).fit(np.asarray(train))
    distances, _ = neighbours.kneighbors(np.asarray(test))
    return distances[:, 0]


def build_leak_distance(X_zas: pd.DataFrame, y_zas: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare nearest-training-row distances for the correct and leaky pipelines.

    The wrong pipeline is reproduced exactly as in Stage 3: global preprocessing,
    SMOTE on all 303 rows, then a 5x5 split over the 432 resampled rows.  Its test
    folds therefore differ from the correct folds; every patient still appears
    exactly once per repeat, so patient-level means are pairable.
    """
    from imblearn.over_sampling import SMOTE
    from src.stage3 import global_encoded, outer_splits as leaky_outer_splits

    features = list(X_zas.columns)
    encoded, names = global_encoded(X_zas, features, scale=True)
    encoded = encoded.reset_index(drop=True)
    y_array = y_zas.to_numpy()
    resampled, y_resampled = SMOTE(random_state=SEED).fit_resample(
        encoded.to_numpy(), y_array
    )
    if not np.allclose(resampled[: len(X_zas)], encoded.to_numpy(), atol=1e-9):
        raise RuntimeError("SMOTE reordered or changed the original rows")
    resampled = pd.DataFrame(resampled, columns=names)
    resampled["row_id"] = np.where(
        np.arange(len(resampled)) < len(X_zas), np.arange(len(resampled)), -1
    )
    leaky_splits = leaky_outer_splits(resampled[names], pd.Series(y_resampled))
    correct_splits = outer_splits(X_zas, y_zas)

    correct_rows: list[dict] = []
    leaky_rows: list[dict] = []
    for split_index, (train_index, test_index) in enumerate(correct_splits):
        repeat = split_index // 5
        fold = split_index % 5
        # Correct pipeline: preprocessing fitted on the training fold only.
        pipeline = build_pipeline("logreg", X_zas)
        pipeline.fit(X_zas.iloc[train_index], y_zas.iloc[train_index])
        train_fold = pipeline[:-1].transform(X_zas.iloc[train_index])
        test_fold = pipeline[:-1].transform(X_zas.iloc[test_index])
        fold_distance = _nn_distance(train_fold, test_fold)

        # Same global space: real training rows only, then with within-fold SMOTE.
        global_train = encoded.iloc[train_index].to_numpy()
        global_test = encoded.iloc[test_index].to_numpy()
        global_real = _nn_distance(global_train, global_test)
        synthetic, _ = SMOTE(random_state=SEED).fit_resample(
            global_train, y_zas.iloc[train_index].to_numpy()
        )
        augmented = np.vstack([global_train, synthetic[len(global_train) :]])
        within_smote = _nn_distance(augmented, global_test)

        for position, row_id in enumerate(X_zas.index[test_index]):
            correct_rows.append(
                {
                    "row_id": int(row_id),
                    "repeat": repeat,
                    "fold": fold,
                    "fold_fit_distance": float(fold_distance[position]),
                    "global_real_distance": float(global_real[position]),
                    "within_fold_smote_distance": float(within_smote[position]),
                }
            )

        leaky_train_index, leaky_test_index = leaky_splits[split_index]
        leaky_train = resampled.iloc[leaky_train_index]
        leaky_test = resampled.iloc[leaky_test_index]
        leaky_all = _nn_distance(leaky_train[names].to_numpy(), leaky_test[names].to_numpy())
        real_train = leaky_train[leaky_train["row_id"] >= 0]
        leaky_real = _nn_distance(
            real_train[names].to_numpy(), leaky_test[names].to_numpy()
        )
        for position, row_id in enumerate(leaky_test["row_id"].to_numpy()):
            if row_id < 0:
                continue
            leaky_rows.append(
                {
                    "row_id": int(row_id),
                    "repeat": repeat,
                    "fold": fold,
                    "leaky_distance": float(leaky_all[position]),
                    "leaky_real_distance": float(leaky_real[position]),
                    "n_leaky_train": len(leaky_train),
                    "n_leaky_real_train": len(real_train),
                }
            )
        if (split_index + 1) % 5 == 0:
            print(f"[distance] repeat {repeat + 1}/5 done", flush=True)

    correct = pd.DataFrame(correct_rows)
    leaky = pd.DataFrame(leaky_rows)
    for frame in (correct, leaky):
        counts = frame.groupby("row_id").size()
        if not (counts == 5).all():
            raise RuntimeError("each patient should appear once per repeat in both pipelines")
    return correct, leaky


def summarise_distance(correct: pd.DataFrame, leaky: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for label, frame, column in (
        ("correct_fold_fit", correct, "fold_fit_distance"),
        ("correct_global_real", correct, "global_real_distance"),
        ("correct_global_within_fold_smote", correct, "within_fold_smote_distance"),
        ("wrong_smote_first_all_train", leaky, "leaky_distance"),
        ("wrong_smote_first_real_train", leaky, "leaky_real_distance"),
    ):
        values = frame[column].to_numpy(dtype=float)
        draws = patient_bootstrap_indices(frame["row_id"].to_numpy(), n_boot=1000, seed=SEED)
        boot = [float(np.median(values[index])) for index in draws]
        low, high = np.percentile(boot, [2.5, 97.5])
        rows.append(
            {
                "pipeline": label,
                "n_rows": len(values),
                "median_distance": float(np.median(values)),
                "median_ci_low": float(low),
                "median_ci_high": float(high),
                "mean_distance": float(np.mean(values)),
            }
        )

    correct_patient = correct.groupby("row_id", as_index=False).agg(
        fold_fit=("fold_fit_distance", "mean"),
        global_real=("global_real_distance", "mean"),
        within_smote=("within_fold_smote_distance", "mean"),
    )
    leaky_patient = leaky.groupby("row_id", as_index=False).agg(
        leaky=("leaky_distance", "mean"),
        leaky_real=("leaky_real_distance", "mean"),
    )
    patient = correct_patient.merge(leaky_patient, on="row_id", how="inner").sort_values("row_id")
    if len(patient) != 303:
        raise RuntimeError(f"patient pairing lost rows: {len(patient)}")
    draws = patient_bootstrap_indices(patient["row_id"].to_numpy(), n_boot=1000, seed=SEED)
    # Only differences within the common global encoded space are meaningful.
    # The fold-fit pipeline uses a different scaler, so its absolute distance
    # is reported descriptively but never subtracted from the global-space rows.
    for label, a, b in (
        ("wrong_smote_first_all_minus_global_real", "leaky", "global_real"),
        ("wrong_smote_first_real_minus_global_real", "leaky_real", "global_real"),
        ("within_fold_smote_minus_global_real", "within_smote", "global_real"),
    ):
        diff = patient[a].to_numpy(dtype=float) - patient[b].to_numpy(dtype=float)
        boot = [float(np.median(diff[index])) for index in draws]
        low, high = np.percentile(boot, [2.5, 97.5])
        rows.append(
            {
                "pipeline": label,
                "n_rows": len(patient),
                "median_distance": float(np.median(diff)),
                "median_ci_low": float(low),
                "median_ci_high": float(high),
                "mean_distance": float(np.mean(diff)),
            }
        )
    return pd.DataFrame(rows)


def plot_distance(summary: pd.DataFrame, correct: pd.DataFrame, leaky: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.9))
    order = [
        "correct_fold_fit",
        "correct_global_real",
        "correct_global_within_fold_smote",
        "wrong_smote_first_all_train",
        "wrong_smote_first_real_train",
    ]
    labels = {
        "correct_fold_fit": "Correct\n(fold-fit)",
        "correct_global_real": "Correct\n(global space,\nreal train)",
        "correct_global_within_fold_smote": "Correct + SMOTE\ninside train fold",
        "wrong_smote_first_all_train": "SMOTE first\n(all train)",
        "wrong_smote_first_real_train": "SMOTE first\n(real train only)",
    }
    subset = summary[summary["pipeline"].isin(order)].set_index("pipeline").loc[order]
    x = np.arange(len(order))
    colours = ["#222222", "#555555", "#2E86AB", "#C0392B", "#E08A82"]
    axes[0].errorbar(
        x,
        subset["median_distance"],
        yerr=[
            subset["median_distance"] - subset["median_ci_low"],
            subset["median_ci_high"] - subset["median_distance"],
        ],
        fmt="o",
        capsize=4,
        color="#222222",
        markersize=6,
    )
    for index, colour in enumerate(colours):
        axes[0].scatter(x[index], subset["median_distance"].iloc[index], color=colour, s=40, zorder=3)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([labels[item] for item in order], fontsize=6.8)
    axes[0].set_ylabel("Median nearest-training-row distance")
    axes[0].set_title("Distance by pipeline (95% patient bootstrap CI)", fontsize=9.5)
    axes[0].grid(axis="y", alpha=0.25)

    correct_patient = correct.groupby("row_id")[["global_real_distance", "within_fold_smote_distance"]].mean()
    leaky_patient = leaky.groupby("row_id")["leaky_distance"].mean()
    axes[1].scatter(
        correct_patient["global_real_distance"],
        leaky_patient.loc[correct_patient.index],
        s=10,
        alpha=0.6,
        color="#C0392B",
        label="SMOTE first vs correct (all train)",
    )
    axes[1].scatter(
        correct_patient["global_real_distance"],
        correct_patient["within_fold_smote_distance"],
        s=10,
        alpha=0.45,
        color="#2E86AB",
        label="SMOTE inside training fold",
    )
    limit = max(
        float(correct_patient["global_real_distance"].max()),
        float(leaky_patient.max()),
        float(correct_patient["within_fold_smote_distance"].max()),
    ) * 1.05
    axes[1].plot([0, limit], [0, limit], color="#555555", linewidth=1, linestyle="--")
    axes[1].set_xlabel("Correct pipeline distance (real training rows)")
    axes[1].set_ylabel("Comparator distance")
    axes[1].set_title("Each point is one patient (mean over repeats)", fontsize=9.5)
    axes[1].legend(frameon=False, fontsize=7)
    axes[1].grid(alpha=0.2)
    fig.suptitle("Leakage mechanism: synthetic training rows sit closer to test rows", fontsize=11)
    fig.text(
        0.01,
        0.01,
        "Distances are Euclidean in the fitted scaled/encoded space. The patient scatter uses the common global space; "
        "the fold-fit distance is shown in the left panel only. No tuning was used.",
        fontsize=7.2,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-figures", action="store_true")
    parser.add_argument("--reuse-internal", action="store_true")
    args = parser.parse_args()
    ensure_dirs()
    check_data_hashes()
    started = time.perf_counter()
    X_zas, y_zas, _ = load_zas()
    X_hd, y_hd, site_hd = load_hd()
    splits = outer_splits(X_zas, y_zas)

    print("Stage 6b: where the AUC went")
    internal_path = REPORTS / "stage6b_internal_oof.csv"
    if args.reuse_internal and internal_path.exists():
        internal = pd.read_csv(internal_path)
        print("[internal] reusing saved OOF")
    else:
        frames = []
        for feature_set in ("core5", "core5_stt"):
            for model in MODELS:
                print(f"[internal] {feature_set} {model}", flush=True)
                frames.append(nested_shared_oof(X_zas, y_zas, feature_set, model, splits))
        internal = pd.concat(frames, ignore_index=True)
        write_csv(internal, internal_path)

    print("[external] core5/core4 experiments")
    core4, core4_deltas, predictions = build_core4(
        X_zas, y_zas, X_hd, y_hd, site_hd
    )
    external_metrics = []
    external_rows: dict[tuple[str, str], pd.DataFrame] = {}
    for feature_set in ("core5", "core5_stt"):
        for model in MODELS:
            key = "core5" if feature_set == "core5" else "core5_stt"
            predictions_frame = predictions.get(("A", key, model))
            if predictions_frame is None:
                predictions_frame = external_predictions(
                    X_zas, y_zas, X_hd, y_hd, site_hd, feature_set, model, "A"
                )
            external_rows[(feature_set, model)] = predictions_frame["pooled_hd"]
            for target, frame in predictions_frame.items():
                external_metrics.append(
                    metrics_row(frame, target, "A", feature_set, model)
                )
    external_metrics = pd.DataFrame(external_metrics)
    write_csv(core4, REPORTS / "stage6b_core4.csv")
    write_csv(pd.DataFrame(core4_deltas), REPORTS / "stage6b_core4_deltas.csv")
    write_csv(external_metrics, REPORTS / "stage6b_external_auc.csv")

    decomposition = build_decomposition(internal, external_metrics)
    decomposition = attach_shift_intervals(decomposition, external_rows)
    write_csv(decomposition, REPORTS / "stage6b_decomposition.csv")

    print("[ceiling] within-site nested CV")
    ceiling = build_ceiling(X_zas, y_zas, X_hd, y_hd, site_hd)
    write_csv(ceiling, REPORTS / "stage6b_ceiling.csv")

    print("[distance] correct vs WRONG_SMOTE_FIRST")
    correct, leaky = build_leak_distance(X_zas, y_zas)
    write_csv(correct, REPORTS / "stage6b_leak_distance_correct_rows.csv")
    write_csv(leaky, REPORTS / "stage6b_leak_distance_leaky_rows.csv")
    distance_summary = summarise_distance(correct, leaky)
    write_csv(distance_summary, REPORTS / "stage6b_leak_distance.csv")

    external_oof = []
    for feature_set in ("core5", "core5_stt"):
        for model in MODELS:
            frame = external_rows[(feature_set, model)].copy()
            external_oof.append(
                frame.assign(
                    dataset="hd_external",
                    experiment="A",
                    feature_set=feature_set,
                    model=model,
                    repeat=-1,
                    fold=-1,
                )
            )
    predictions_table = pd.concat(
        [internal.assign(dataset="zas_internal", experiment="internal")]
        + external_oof,
        ignore_index=True,
    )
    write_csv(predictions_table, REPORTS / "stage6b_predictions.csv")

    if not args.skip_figures:
        plot_decomposition(decomposition, FIGURES / "auc_decomposition.png")
        plot_distance(distance_summary, correct, leaky, FIGURES / "leak_distance.png")
        print(f"[saved] figures in {FIGURES.relative_to(REPORTS.parent)}")

    display = decomposition.copy()
    display["full"] = display.apply(
        lambda r: fmt_ci(r.full_internal_auc, r.full_internal_low, r.full_internal_high), axis=1
    )
    display["core_internal"] = display.apply(
        lambda r: fmt_ci(r.core_internal_auc, r.core_internal_low, r.core_internal_high), axis=1
    )
    display["core_external"] = display.apply(
        lambda r: fmt_ci(r.core_external_auc, r.core_external_low, r.core_external_high), axis=1
    )
    display["feature_loss_ci"] = display.apply(
        lambda r: fmt_ci(r.feature_loss, r.feature_loss_low, r.feature_loss_high), axis=1
    )
    display["shift_loss_ci"] = display.apply(
        lambda r: fmt_ci(r.shift_loss, r.shift_loss_low, r.shift_loss_high), axis=1
    )
    print_table(
        "Where the AUC went",
        display[
            ["model_label", "feature_set", "full", "core_internal", "core_external", "feature_loss_ci", "shift_loss_ci"]
        ],
    )
    print_table(
        "Core4 chest-pain removal: paired AUC change vs core5 (95% CI)",
        pd.DataFrame(core4_deltas)[
            ["experiment", "model", "target", "delta_auc", "delta_low", "delta_high"]
        ],
    )
    print_table(
        "Within-site ceiling vs ZAS-trained core5",
        ceiling[
            [
                "site", "n", "n_events", "n_normals", "site_cv_auc", "site_cv_low",
                "site_cv_high", "zas_auc", "zas_low", "zas_high", "difference",
                "difference_low", "difference_high", "reliable",
            ]
        ],
    )
    print_table("Leakage distance", distance_summary)

    logreg_core = decomposition[
        (decomposition["model"] == "logreg") & (decomposition["feature_set"] == "core5")
    ].iloc[0]
    cp_rows = pd.DataFrame(core4_deltas)
    cp_mean = float(
        cp_rows[(cp_rows["model"] == "logreg") & (cp_rows["experiment"] == "A")]["delta_auc"].mean()
    )
    ceil_reliable = ceiling[ceiling["reliable"]]
    leak = distance_summary.set_index("pipeline")
    print_summary(
        [
            f"LogReg core5 keeps AUC {logreg_core['core_internal_auc']:.3f} internally, and the full set gives "
            f"{logreg_core['full_internal_auc']:.3f}; the paired feature loss is {logreg_core['feature_loss']:+.3f}.",
            f"Moving core5 to pooled HD costs a further {logreg_core['shift_loss']:+.3f} AUC; the external estimate is "
            f"{logreg_core['core_external_auc']:.3f} with a wide interval.",
            f"Removing typical chest pain changes external AUC by {cp_mean:+.3f} on average across sites for LogReg experiment A; "
            "site-level paired intervals show whether that is distinguishable from zero.",
            f"Within-site LogReg core5 AUC is available for {len(ceil_reliable)} reliable site(s); the ZAS-trained model is compared on the same patients.",
            f"Test rows sit at median distance {leak.loc['wrong_smote_first_all_train', 'median_distance']:.3f} from training rows when SMOTE runs first, "
            f"versus {leak.loc['correct_global_real', 'median_distance']:.3f} for the correct pipeline in the same global space; this is an audit, not a performance claim.",
        ]
    )
    print(f"Total runtime: {time.perf_counter() - started:.1f}s")


if __name__ == "__main__":
    main()
