"""Stage 6h: cross-fit post-hoc calibration of all 12 Stage 6g models.

The analysis takes the pooled Stage 6g out-of-fold probabilities and fits a
separate cross-fitted post-hoc calibrator per repeat and model.  It is
cross-fitted post-hoc recalibration, not fully nested calibration: the OOF
predictions used to fit a calibrator come from models whose training folds may
have contained the evaluated patient.  Strict nesting would need refits.
"""

from __future__ import annotations

import argparse
import sys
import time
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.stage6_common import (
    FIGURES,
    N_SPLITS,
    REPORTS,
    ROOT,
    SEED,
    calibration_slope_intercept,
    check_data_hashes,
    ece,
    ensure_dirs,
    logit,
    patient_bootstrap_indices,
    reliability_bins,
)
from src.stage6g import (
    REPORT_LABELS,
    _verdict_holm,
    format_p_value,
    holm_adjust,
    p_floor,
    paired_bootstrap_from_engine,
)

README_PATH = ROOT / "README.md"
STAGE6H_START = "<!-- STAGE6H_START -->"
STAGE6H_END = "<!-- STAGE6H_END -->"

CALIBRATORS = ("none", "platt", "isotonic")
CALIBRATOR_LABELS = {
    "none": "None (raw)",
    "platt": "Platt",
    "isotonic": "Isotonic",
}
CALIBRATION_FOLDS = 5
CI_DRAWS = 1000
P_DRAWS = 10000
ECE_BINS = 10
ECE_THRESHOLD = 0.05
SATURATION_THRESHOLD = 0.20
SATURATION_LOW = 0.01
SATURATION_HIGH = 0.99
Q1_MODEL = "elasticnet"
Q2_FAMILY = (
    "logreg",
    "random_forest",
    "xgboost",
    "svm",
    "lightgbm",
    "stack",
    "knn",
    "mlp_v2",
    "elasticnet",
    "ebm",
)
Q2_EXCLUDED = ("gnb", "mlp")
STATUS_EXPLORATORY = "secondary, exploratory"
ECE_RULE_TEXT = "not rescued = ECE > 0.05 OR saturation share (p<0.01 or p>0.99) > 0.20"

QUESTIONS = (
    "- Q1 (primary): after cross-fitted calibration, does elastic-net's Brier "
    "advantage over LogReg (raw: -0.0154) persist? Evaluate separately for "
    "Platt and isotonic, vs LogReg calibrated the same way.",
    "- Q2 (secondary): does the Brier spread (max-min and SD) across the ten "
    "models that tie on AUC (logreg, random_forest, xgboost, svm, lightgbm, "
    "stack, knn, mlp_v2, elasticnet, ebm) shrink after calibration? gnb and "
    "mlp v1 are excluded from this family; say so and why (they are clearly "
    "worse on AUC).",
    "- Q3 (descriptive): which models are NOT rescued? Pre-declared rule: "
    "\"not rescued\" = after calibration ECE > 0.05 OR saturation share "
    "(share of p<0.01 or p>0.99) > 0.20. These thresholds are fixed now and "
    "are not to be changed after seeing results.",
)

CAVEAT_TEXT = (
    "The OOF predictions used to fit each calibrator come from models whose "
    "training folds may have contained the evaluated patient, so this is "
    "cross-fitted post-hoc recalibration, not fully nested calibration; "
    "strict nesting would need refits (EBM alone took 75 min)."
)

STRICT_CHECK_MESSAGE = (
    "not implemented: Stage 6h is cross-fitted post-hoc calibration, not "
    "fully nested"
)

COLORS = {
    "paper": "#FFFFFF",
    "ink": "#1F2933",
    "muted": "#6B7280",
    "accent": "#2A6F97",
    "grid": "#E5E7EB",
    "diagonal": "#9CA3AF",
    "hist": "#CBD5E1",
    "line": "#7B8794",
}


def model_order_from_frame(frame: pd.DataFrame) -> list[str]:
    return list(dict.fromkeys(frame["model"].astype(str)))


def load_stage6g_oof() -> pd.DataFrame:
    path = REPORTS / "stage6g_oof.csv"
    if not path.exists():
        raise RuntimeError(f"missing Stage 6g OOF input: {path}")
    frame = pd.read_csv(path)
    required = {"model", "row_id", "repeat", "fold", "y_true", "p"}
    missing = required.difference(frame.columns)
    if missing:
        raise RuntimeError(f"stage6g_oof.csv missing columns: {sorted(missing)}")
    models = model_order_from_frame(frame)
    if len(models) != 12:
        raise RuntimeError(f"expected 12 models in stage6g_oof.csv, got {len(models)}")
    counts = frame.groupby("model").size()
    if not (counts == counts.iloc[0]).all():
        raise RuntimeError("stage6g_oof.csv does not have equal rows per model")
    if int(counts.iloc[0]) != 1515:
        raise RuntimeError(
            f"expected 1515 rows per model in stage6g_oof.csv, got {int(counts.iloc[0])}"
        )
    if frame["row_id"].nunique() != 303 or frame["repeat"].nunique() != 5:
        raise RuntimeError("stage6g_oof.csv must contain 303 patients and 5 repeats")
    truth_per_patient = frame.groupby("row_id")["y_true"].nunique()
    if int(truth_per_patient.max()) != 1:
        raise RuntimeError("y_true is not constant within each patient")
    if not frame["p"].notna().all():
        raise RuntimeError("stage6g_oof.csv contains missing probabilities")
    if not frame["p"].between(0.0, 1.0).all():
        raise RuntimeError("stage6g_oof.csv probabilities are outside [0, 1]")
    return frame


def patient_truth(oof: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    patient = (
        oof[["row_id", "y_true"]]
        .drop_duplicates()
        .sort_values("row_id")
        .reset_index(drop=True)
    )
    if len(patient) != 303:
        raise RuntimeError(f"expected 303 patients, got {len(patient)}")
    return (
        patient["row_id"].to_numpy(dtype=int),
        patient["y_true"].to_numpy(dtype=int),
    )


def calibration_fold_assignment(
    patient_ids: np.ndarray, patient_y: np.ndarray, repeat: int
) -> pd.Series:
    ids = np.asarray(patient_ids, dtype=int)
    y = np.asarray(patient_y, dtype=int)
    splitter = StratifiedKFold(
        n_splits=CALIBRATION_FOLDS,
        shuffle=True,
        random_state=SEED + int(repeat),
    )
    assignment = np.full(len(ids), -1, dtype=int)
    for cal_fold, (_, test_index) in enumerate(
        splitter.split(np.zeros((len(ids), 1)), y)
    ):
        assignment[test_index] = cal_fold
    if (assignment < 0).any():
        raise RuntimeError("calibration fold assignment left patients unassigned")
    return pd.Series(assignment, index=ids, name="cal_fold")


def fit_calibrator(calibrator: str, p_fit: np.ndarray, y_fit: np.ndarray):
    p_fit = np.asarray(p_fit, dtype=float)
    y_fit = np.asarray(y_fit, dtype=int)
    if calibrator == "none":
        return None
    if calibrator == "platt":
        estimator = LogisticRegression(C=1e6, solver="lbfgs")
        estimator.fit(logit(p_fit).reshape(-1, 1), y_fit)
        return estimator
    if calibrator == "isotonic":
        estimator = IsotonicRegression(
            out_of_bounds="clip", y_min=0, y_max=1
        )
        estimator.fit(p_fit, y_fit)
        return estimator
    raise ValueError(f"unknown calibrator: {calibrator}")


def apply_calibrator(calibrator: str, fitted, p_apply: np.ndarray) -> np.ndarray:
    p_apply = np.asarray(p_apply, dtype=float)
    if calibrator == "none":
        return p_apply.copy()
    if calibrator == "platt":
        values = fitted.predict_proba(logit(p_apply).reshape(-1, 1))[:, 1]
        return np.clip(values, 0.0, 1.0)
    if calibrator == "isotonic":
        values = fitted.predict(p_apply)
        return np.clip(values, 0.0, 1.0)
    raise ValueError(f"unknown calibrator: {calibrator}")


def cross_fit_calibrator(
    p_raw: np.ndarray,
    y: np.ndarray,
    row_ids: np.ndarray,
    cal_folds: np.ndarray,
    calibrator: str,
) -> tuple[np.ndarray, list[dict]]:
    """Fit on other calibration folds, apply to one fold at a time."""
    p_raw = np.asarray(p_raw, dtype=float)
    y = np.asarray(y, dtype=int)
    row_ids = np.asarray(row_ids, dtype=int)
    cal_folds = np.asarray(cal_folds, dtype=int)
    if not (len(p_raw) == len(y) == len(row_ids) == len(cal_folds)):
        raise ValueError("p_raw, y, row_ids and cal_folds must have equal length")
    if len(np.unique(cal_folds)) != CALIBRATION_FOLDS:
        raise ValueError("expected all five calibration folds to be present")
    p_cal = np.full(len(p_raw), np.nan, dtype=float)
    audit: list[dict] = []
    for cal_fold in range(CALIBRATION_FOLDS):
        apply_mask = cal_folds == cal_fold
        fit_mask = ~apply_mask
        fit_ids = set(row_ids[fit_mask].tolist())
        apply_ids = set(row_ids[apply_mask].tolist())
        if fit_ids & apply_ids:
            raise RuntimeError(
                f"calibration fit/applied patient overlap in fold {cal_fold}"
            )
        if len(np.unique(y[fit_mask])) < 2:
            raise RuntimeError(
                f"calibration fold {cal_fold} has a single class in fit rows"
            )
        fitted = fit_calibrator(calibrator, p_raw[fit_mask], y[fit_mask])
        p_cal[apply_mask] = apply_calibrator(
            calibrator, fitted, p_raw[apply_mask]
        )
        audit.append(
            {
                "cal_fold": cal_fold,
                "fit_patient_ids": row_ids[fit_mask].copy(),
                "applied_patient_ids": row_ids[apply_mask].copy(),
            }
        )
    if not np.isfinite(p_cal).all() or not ((p_cal >= 0.0) & (p_cal <= 1.0)).all():
        raise RuntimeError(f"{calibrator} produced invalid calibrated probabilities")
    return p_cal, audit


def build_calibrated_oof(
    oof: pd.DataFrame,
    repeats: list[int] | None = None,
    model_order: list[str] | None = None,
) -> pd.DataFrame:
    all_model_order = model_order or model_order_from_frame(oof)
    patient_ids, patient_y = patient_truth(oof)
    truth_by_id = dict(zip(patient_ids, patient_y))
    repeat_values = (
        sorted(int(value) for value in oof["repeat"].unique())
        if repeats is None
        else list(repeats)
    )
    frames: list[pd.DataFrame] = []
    for repeat in repeat_values:
        fold_map = calibration_fold_assignment(
            patient_ids, patient_y, int(repeat)
        )
        for model in all_model_order:
            base = (
                oof[
                    (oof["model"] == model)
                    & (oof["repeat"] == int(repeat))
                ]
                .sort_values(["row_id", "fold"])
                .reset_index(drop=True)
            )
            if len(base) != len(patient_ids):
                raise RuntimeError(
                    f"{model} repeat {repeat}: expected 303 OOF rows, got {len(base)}"
                )
            if not np.array_equal(
                base["row_id"].to_numpy(dtype=int), patient_ids
            ):
                raise RuntimeError(
                    f"{model} repeat {repeat}: patient rows do not align"
                )
            expected_y = np.array(
                [truth_by_id[int(pid)] for pid in base["row_id"]], dtype=int
            )
            if not np.array_equal(base["y_true"].to_numpy(dtype=int), expected_y):
                raise RuntimeError(
                    f"{model} repeat {repeat}: y_true does not align with patient truth"
                )
            p_raw = base["p"].to_numpy(dtype=float)
            cal_folds = (
                base["row_id"].map(fold_map).to_numpy(dtype=int)
            )
            for calibrator in CALIBRATORS:
                p_cal, _ = cross_fit_calibrator(
                    p_raw,
                    base["y_true"].to_numpy(dtype=int),
                    base["row_id"].to_numpy(dtype=int),
                    cal_folds,
                    calibrator,
                )
                frames.append(
                    pd.DataFrame(
                        {
                            "model": model,
                            "calibrator": calibrator,
                            "row_id": base["row_id"].to_numpy(dtype=int),
                            "repeat": base["repeat"].to_numpy(dtype=int),
                            "fold": base["fold"].to_numpy(dtype=int),
                            "cal_fold": cal_folds,
                            "y_true": base["y_true"].to_numpy(dtype=int),
                            "p_raw": p_raw,
                            "p_cal": p_cal,
                        }
                    )
                )
    calibrated = pd.concat(frames, ignore_index=True)
    model_rank = {model: idx for idx, model in enumerate(all_model_order)}
    calibrator_rank = {
        calibrator: idx for idx, calibrator in enumerate(CALIBRATORS)
    }
    calibrated["_model_rank"] = calibrated["model"].map(model_rank)
    calibrated["_cal_rank"] = calibrated["calibrator"].map(calibrator_rank)
    calibrated = (
        calibrated.sort_values(
            ["_model_rank", "_cal_rank", "repeat", "row_id"], kind="mergesort"
        )
        .drop(columns=["_model_rank", "_cal_rank"])
        .reset_index(drop=True)
    )
    return calibrated[
        [
            "model",
            "calibrator",
            "row_id",
            "repeat",
            "fold",
            "cal_fold",
            "y_true",
            "p_raw",
            "p_cal",
        ]
    ]


CALIBRATION_CI_KEYS = (
    ("brier", "brier", "brier_valid_draws"),
    ("calibration_slope", "calibration_slope", "slope_valid_draws"),
    ("calibration_intercept", "calibration_intercept", "intercept_valid_draws"),
    ("ece_10bin", "ece_10bin", "ece_valid_draws"),
    ("saturation_rate", "saturation_rate", "saturation_valid_draws"),
    ("roc_auc_before", "roc_auc_before", "auc_before_valid_draws"),
    ("roc_auc_after", "roc_auc_after", "auc_after_valid_draws"),
    ("n_distinct_p_cal", "n_distinct_p_cal", "n_distinct_valid_draws"),
)


def _fast_slope_intercept(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Unpenalized logistic slope/intercept for bootstrap draws (fast Newton)."""
    y_f = np.asarray(y, dtype=float)
    x = logit(p)
    mean_y = float(np.clip(y_f.mean(), 1e-6, 1.0 - 1e-6))
    beta = np.array([np.log(mean_y / (1.0 - mean_y)), 0.0], dtype=float)
    for _ in range(80):
        eta = beta[0] + beta[1] * x
        mu = expit(eta)
        w = np.maximum(mu * (1.0 - mu), 1e-12)
        g0 = float(np.sum(mu - y_f))
        g1 = float(np.sum((mu - y_f) * x))
        h00 = float(np.sum(w))
        h01 = float(np.sum(w * x))
        h11 = float(np.sum(w * x * x))
        det = h00 * h11 - h01 * h01
        if not np.isfinite(det) or abs(det) < 1e-15:
            break
        step0 = (h11 * g0 - h01 * g1) / det
        step1 = (-h01 * g0 + h00 * g1) / det
        beta[0] -= step0
        beta[1] -= step1
        if max(abs(step0), abs(step1)) < 1e-12:
            return float(beta[1]), float(beta[0])
    return calibration_slope_intercept(y, p)


def _ci_from_draws(values: list[float], n_boot: int) -> tuple[float, float, int]:
    finite = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if len(finite) < max(100, int(0.5 * n_boot)):
        return float("nan"), float("nan"), int(len(finite))
    low, high = np.percentile(finite, [2.5, 97.5])
    return float(low), float(high), int(len(finite))


def calibration_point_metrics(
    y: np.ndarray, p_raw: np.ndarray, p_cal: np.ndarray
) -> dict[str, float]:
    y = np.asarray(y, dtype=int)
    p_raw = np.asarray(p_raw, dtype=float)
    p_cal = np.asarray(p_cal, dtype=float)
    slope, intercept = calibration_slope_intercept(y, p_cal)
    point = {
        "brier": float(np.mean((p_cal - y) ** 2)),
        "calibration_slope": float(slope),
        "calibration_intercept": float(intercept),
        "ece_10bin": float(ece(y, p_cal, bins=ECE_BINS, quantile=False)),
        "saturation_rate": float(
            np.mean((p_cal < SATURATION_LOW) | (p_cal > SATURATION_HIGH))
        ),
        "roc_auc_before": float(roc_auc_score(y, p_raw)),
        "roc_auc_after": float(roc_auc_score(y, p_cal)),
        "n_distinct_p_raw": int(np.unique(p_raw).size),
        "n_distinct_p_cal": int(np.unique(p_cal).size),
    }
    point["auc_change_pooled"] = (
        point["roc_auc_after"] - point["roc_auc_before"]
    )
    return point


def calibration_bootstrap(
    y: np.ndarray,
    p_raw: np.ndarray,
    p_cal: np.ndarray,
    patient_ids: np.ndarray,
    n_boot: int = CI_DRAWS,
    seed: int = SEED,
) -> dict[str, float]:
    """Point metrics plus 1,000-draw patient-cluster bootstrap 95% CIs."""
    y = np.asarray(y, dtype=int)
    p_raw = np.asarray(p_raw, dtype=float)
    p_cal = np.asarray(p_cal, dtype=float)
    patient_ids = np.asarray(patient_ids)
    output: dict[str, float] = calibration_point_metrics(y, p_raw, p_cal)
    draws = patient_bootstrap_indices(patient_ids, n_boot=n_boot, seed=seed)
    values: dict[str, list[float]] = {
        key: [] for key, _, _ in CALIBRATION_CI_KEYS
    }
    for index in draws:
        yy = y[index]
        if len(np.unique(yy)) < 2:
            continue
        pr = p_raw[index]
        pc = p_cal[index]
        slope, intercept = _fast_slope_intercept(yy, pc)
        values["brier"].append(float(np.mean((pc - yy) ** 2)))
        values["calibration_slope"].append(float(slope))
        values["calibration_intercept"].append(float(intercept))
        values["ece_10bin"].append(
            float(ece(yy, pc, bins=ECE_BINS, quantile=False))
        )
        values["saturation_rate"].append(
            float(
                np.mean((pc < SATURATION_LOW) | (pc > SATURATION_HIGH))
            )
        )
        values["roc_auc_before"].append(float(roc_auc_score(yy, pr)))
        values["roc_auc_after"].append(float(roc_auc_score(yy, pc)))
        values["n_distinct_p_cal"].append(float(np.unique(pc).size))
    for key, prefix, count_key in CALIBRATION_CI_KEYS:
        low, high, count = _ci_from_draws(values[key], n_boot)
        output[f"{prefix}_ci_low"] = low
        output[f"{prefix}_ci_high"] = high
        output[count_key] = count
    return output


def build_calibration_table(cal_oof: pd.DataFrame) -> pd.DataFrame:
    model_order = model_order_from_frame(cal_oof)
    rows: list[dict] = []
    for model in model_order:
        for calibrator in CALIBRATORS:
            sub = (
                cal_oof[
                    (cal_oof["model"] == model)
                    & (cal_oof["calibrator"] == calibrator)
                ]
                .sort_values(["row_id", "repeat", "fold"])
                .reset_index(drop=True)
            )
            if sub.empty:
                raise RuntimeError(
                    f"missing calibrated rows for {model}/{calibrator}"
                )
            y = sub["y_true"].to_numpy(dtype=int)
            p_raw = sub["p_raw"].to_numpy(dtype=float)
            p_cal = sub["p_cal"].to_numpy(dtype=float)
            ids = sub["row_id"].to_numpy(dtype=int)
            metrics = calibration_bootstrap(y, p_raw, p_cal, ids)
            prevalence = float(y.mean())
            rows.append(
                {
                    "model": model,
                    "model_label": REPORT_LABELS[model],
                    "calibrator": calibrator,
                    "calibrator_label": CALIBRATOR_LABELS[calibrator],
                    "n": int(len(sub)),
                    "n_patients": int(sub["row_id"].nunique()),
                    "n_events": int(y.sum()),
                    "n_normals": int((y == 0).sum()),
                    "prevalence": prevalence,
                    "brier_no_skill": float(prevalence * (1.0 - prevalence)),
                    **metrics,
                }
            )
    return pd.DataFrame(rows)


def _brier_bootstrap_engine(
    aligned: dict[str, pd.DataFrame],
    model_order: list[str],
    baseline: pd.DataFrame,
    n_draws: int = P_DRAWS,
    ci_draws: int = CI_DRAWS,
) -> dict:
    """Stage 6g shared patient draws, evaluating only the Brier score."""
    y = baseline["y_true"].to_numpy(dtype=int)
    ids = baseline["row_id"].to_numpy()
    p_matrix = np.stack(
        [aligned[model]["p"].to_numpy(dtype=float) for model in model_order]
    )
    points = {
        model: {
            "brier": float(np.mean((p_matrix[idx] - y) ** 2))
        }
        for idx, model in enumerate(model_order)
    }
    draws = patient_bootstrap_indices(ids, n_boot=n_draws, seed=SEED)
    all_values: dict[str, list[float]] = {model: [] for model in model_order}
    ci_values: dict[str, list[float]] = {model: [] for model in model_order}
    for draw_number, index in enumerate(draws, start=1):
        yy = y[index]
        if len(np.unique(yy)) < 2:
            continue
        briers = np.mean(
            (p_matrix[:, index] - yy[np.newaxis, :]) ** 2, axis=1
        )
        in_ci = draw_number <= ci_draws
        for idx, model in enumerate(model_order):
            value = float(briers[idx])
            all_values[model].append(value)
            if in_ci:
                ci_values[model].append(value)
    return {
        "n_draws": n_draws,
        "ci_draws": ci_draws,
        "points": points,
        "brier": {
            "all": {
                model: np.asarray(values, dtype=float)
                for model, values in all_values.items()
            },
            "ci": {
                model: np.asarray(values, dtype=float)
                for model, values in ci_values.items()
            },
        },
    }


def build_paired_brier(cal_oof: pd.DataFrame) -> pd.DataFrame:
    model_order = model_order_from_frame(cal_oof)
    all_rows: list[pd.DataFrame] = []
    for calibrator in CALIBRATORS:
        sub_all = cal_oof[cal_oof["calibrator"] == calibrator]
        baseline = (
            sub_all[sub_all["model"] == "logreg"]
            .sort_values(["row_id", "repeat", "fold"])
            .reset_index(drop=True)
        )
        aligned: dict[str, pd.DataFrame] = {}
        for model in model_order:
            frame = (
                sub_all[sub_all["model"] == model]
                .sort_values(["row_id", "repeat", "fold"])
                .reset_index(drop=True)
            )
            if len(frame) != len(baseline):
                raise RuntimeError(
                    f"{model}/{calibrator}: row count differs from LogReg"
                )
            for column in ("row_id", "repeat", "fold", "y_true"):
                if not np.array_equal(
                    frame[column].to_numpy(), baseline[column].to_numpy()
                ):
                    raise RuntimeError(
                        f"{model}/{calibrator}: {column} does not align with LogReg"
                    )
            aligned_frame = frame.copy()
            aligned_frame["p"] = aligned_frame["p_cal"].to_numpy(dtype=float)
            aligned[model] = aligned_frame
        engine = _brier_bootstrap_engine(aligned, model_order, baseline)
        rows: list[dict] = []
        for model in model_order:
            if model == "logreg":
                continue
            boot = paired_bootstrap_from_engine(
                engine, "brier", model, "logreg"
            )
            label = REPORT_LABELS[model]
            difference = float(boot["difference"])
            ci_low = float(boot["ci_low"])
            ci_high = float(boot["ci_high"])
            if not np.isfinite(ci_low):
                verdict = "not estimable"
            elif ci_low <= 0.0 <= ci_high:
                verdict = "no clear difference"
            elif difference > 0:
                verdict = "higher Brier than LogReg"
            else:
                verdict = "lower Brier than LogReg"
            rows.append(
                {
                    "calibrator": calibrator,
                    "calibrator_label": CALIBRATOR_LABELS[calibrator],
                    "model": model,
                    "model_label": label,
                    "comparison": (
                        f"Brier({label}) minus Brier(LogReg), "
                        f"{CALIBRATOR_LABELS[calibrator]}"
                    ),
                    "difference": difference,
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                    "bootstrap_p": float(boot["bootstrap_p"]),
                    "bootstrap_p_holm": float("nan"),
                    "valid_draws": int(boot["valid_draws"]),
                    "p_valid_draws": int(boot["p_valid_draws"]),
                    "verdict": verdict,
                    "verdict_holm": "not estimable",
                    "status": STATUS_EXPLORATORY,
                    "question": "Q1" if model == Q1_MODEL else "",
                    "note": (
                        "Brier(model calibrated) minus Brier(LogReg calibrated "
                        "the same way); negative favors model; CI 1,000 draws, "
                        "p 10,000 draws; secondary, exploratory"
                    ),
                }
            )
        calibrated_rows = pd.DataFrame(rows)
        calibrated_rows["bootstrap_p_holm"] = holm_adjust(
            calibrated_rows["bootstrap_p"].to_numpy(dtype=float)
        )
        calibrated_rows["verdict_holm"] = [
            _verdict_holm(
                difference,
                ci_low,
                ci_high,
                p_holm,
                "higher Brier than LogReg",
                "lower Brier than LogReg",
            )
            for difference, ci_low, ci_high, p_holm in zip(
                calibrated_rows["difference"],
                calibrated_rows["ci_low"],
                calibrated_rows["ci_high"],
                calibrated_rows["bootstrap_p_holm"],
            )
        ]
        all_rows.append(calibrated_rows)
    paired = pd.concat(all_rows, ignore_index=True)
    return paired[
        [
            "calibrator",
            "calibrator_label",
            "model",
            "model_label",
            "comparison",
            "difference",
            "ci_low",
            "ci_high",
            "bootstrap_p",
            "bootstrap_p_holm",
            "valid_draws",
            "p_valid_draws",
            "verdict",
            "verdict_holm",
            "status",
            "question",
            "note",
        ]
    ]


def build_spread(calibration: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for calibrator in CALIBRATORS:
        subset = calibration[
            (calibration["calibrator"] == calibrator)
            & (calibration["model"].isin(Q2_FAMILY))
        ]
        if len(subset) != len(Q2_FAMILY):
            raise RuntimeError(
                f"Q2 family has {len(subset)} models for {calibrator}, "
                f"expected {len(Q2_FAMILY)}"
            )
        brier = subset["brier"].to_numpy(dtype=float)
        rows.append(
            {
                "calibrator": calibrator,
                "calibrator_label": CALIBRATOR_LABELS[calibrator],
                "n_models": int(len(subset)),
                "min_brier": float(brier.min()),
                "max_brier": float(brier.max()),
                "max_minus_min": float(brier.max() - brier.min()),
                "mean_brier": float(brier.mean()),
                "sd_brier": float(brier.std(ddof=1)),
                "excluded_models": ",".join(Q2_EXCLUDED),
                "excluded_reason": "clearly worse on AUC (pre-declared exclusion)",
                "status": STATUS_EXPLORATORY,
                "note": (
                    "Brier spread across the pre-declared ten-model AUC-tied "
                    "family; secondary, exploratory"
                ),
            }
        )
    return pd.DataFrame(rows)


def build_not_rescued(calibration: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for _, row in calibration.iterrows():
        ece_value = float(row["ece_10bin"])
        saturation = float(row["saturation_rate"])
        ece_flag = bool(ece_value > ECE_THRESHOLD)
        saturation_flag = bool(saturation > SATURATION_THRESHOLD)
        reasons: list[str] = []
        if ece_flag:
            reasons.append("ECE > 0.05")
        if saturation_flag:
            reasons.append("saturation > 0.20")
        rows.append(
            {
                "model": row["model"],
                "model_label": row["model_label"],
                "calibrator": row["calibrator"],
                "calibrator_label": row["calibrator_label"],
                "ece_10bin": ece_value,
                "saturation_rate": saturation,
                "ece_threshold": ECE_THRESHOLD,
                "saturation_threshold": SATURATION_THRESHOLD,
                "ece_above_threshold": ece_flag,
                "saturation_above_threshold": saturation_flag,
                "not_rescued": bool(ece_flag or saturation_flag),
                "reason": "; ".join(reasons),
                "status": STATUS_EXPLORATORY,
                "rule": ECE_RULE_TEXT,
            }
        )
    return pd.DataFrame(rows)


def _wrap_label(label: str, width: int = 18) -> str:
    return "\n".join(textwrap.wrap(label, width=width)) or label


def _before_after_no_skill(cal_oof: pd.DataFrame) -> float:
    baseline = cal_oof[
        (cal_oof["model"] == "logreg")
        & (cal_oof["calibrator"] == "none")
    ]
    y = baseline["y_true"].to_numpy(dtype=int)
    prevalence = float(y.mean())
    return float(prevalence * (1.0 - prevalence))


def plot_before_after(
    calibration: pd.DataFrame, cal_oof: pd.DataFrame, path: Path
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    briers = {
        (row["model"], row["calibrator"]): float(row["brier"])
        for _, row in calibration.iterrows()
    }
    labels = (
        calibration.drop_duplicates("model")
        .set_index("model")["model_label"]
        .to_dict()
    )
    models = sorted(
        calibration["model"].unique(), key=lambda m: briers[(m, "none")]
    )
    no_skill = _before_after_no_skill(cal_oof)
    all_briers = np.asarray(list(briers.values()), dtype=float)
    x_min = max(0.0, float(all_briers.min()) - 0.006)
    x_max = max(float(no_skill), float(all_briers.max())) + 0.010
    rc = {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": COLORS["muted"],
        "axes.labelcolor": COLORS["ink"],
        "xtick.color": COLORS["ink"],
        "ytick.color": COLORS["ink"],
        "text.color": COLORS["ink"],
    }
    with plt.rc_context(rc):
        fig, ax = plt.subplots(figsize=(7.2, 7.0), facecolor=COLORS["paper"])
        fig.subplots_adjust(left=0.25, right=0.985, top=0.88, bottom=0.11)
        offset = 0.15
        for idx, model in enumerate(models):
            color = COLORS["accent"] if model == "logreg" else COLORS["muted"]
            raw = briers[(model, "none")]
            platt = briers[(model, "platt")]
            isotonic = briers[(model, "isotonic")]
            zorder = 5 if model == "logreg" else 3
            alpha = 1.0 if model == "logreg" else 0.9
            ax.plot(
                [raw, platt], [idx, idx + offset], color=color,
                lw=1.0, alpha=0.65 * alpha, zorder=1,
            )
            ax.plot(
                [raw, isotonic], [idx, idx - offset], color=color,
                lw=1.0, alpha=0.65 * alpha, zorder=1,
            )
            ax.plot(
                [raw], [idx], marker="o", markersize=4.2,
                markerfacecolor=COLORS["paper"], markeredgecolor=color,
                markeredgewidth=1.1, linestyle="none", zorder=zorder,
            )
            ax.plot(
                [platt], [idx + offset], marker="o", markersize=4.0,
                color=color, linestyle="none", zorder=zorder, alpha=alpha,
            )
            ax.plot(
                [isotonic], [idx - offset], marker="D", markersize=3.6,
                color=color, linestyle="none", zorder=zorder, alpha=alpha,
            )
        ax.axvline(no_skill, color="#3F3F3F", ls="--", lw=1.0, zorder=0)
        ax.text(
            no_skill - 0.003,
            -0.62,
            f"No-skill = {no_skill:.3f}",
            ha="right",
            va="center",
            fontsize=6.5,
            color="#3F3F3F",
        )
        ax.set_yticks(np.arange(len(models)))
        ax.set_yticklabels(
            [labels.get(model, model) for model in models], fontsize=6.7
        )
        ax.set_ylim(len(models) - 0.45, -0.75)
        ax.set_xlim(x_min, x_max)
        ax.set_xlabel("Brier score (lower is better)", fontsize=7.2)
        ax.set_title(
            "Stage 6h Brier score before and after cross-fitted calibration",
            fontsize=8.6,
            loc="left",
            pad=8,
            fontweight="bold",
        )
        ax.tick_params(axis="x", labelsize=6.6, length=2.5)
        ax.tick_params(axis="y", length=2.0)
        ax.grid(axis="x", color=COLORS["grid"], lw=0.5, zorder=0)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color("#B8C0CA")
        legend_handles = [
            Line2D(
                [], [], marker="o", linestyle="none", markersize=4.2,
                markerfacecolor=COLORS["paper"],
                markeredgecolor=COLORS["ink"], label="Raw (none)",
            ),
            Line2D(
                [], [], marker="o", linestyle="none", markersize=4.0,
                color=COLORS["muted"], label="Platt",
            ),
            Line2D(
                [], [], marker="D", linestyle="none", markersize=3.6,
                color=COLORS["muted"], label="Isotonic",
            ),
            Line2D(
                [], [], marker="o", linestyle="none", markersize=4.0,
                color=COLORS["accent"], label="LogReg (accent)",
            ),
        ]
        ax.legend(
            handles=legend_handles,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.105),
            ncol=4,
            frameon=False,
            fontsize=6.4,
            handletextpad=0.4,
            columnspacing=1.1,
            borderaxespad=0.0,
        )
        fig.savefig(
            path, dpi=220, facecolor=COLORS["paper"], bbox_inches="tight"
        )
        plt.close(fig)


def plot_reliability_after(
    cal_oof: pd.DataFrame, calibration: pd.DataFrame, path: Path
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    model_order = model_order_from_frame(cal_oof)
    n_models = len(model_order)
    ncols = 4
    nrows = max(1, (n_models + ncols - 1) // ncols)
    platt_cal = calibration[calibration["calibrator"] == "platt"].set_index(
        "model"
    )
    n_rows = int(calibration["n"].iloc[0])
    n_patients = int(calibration["n_patients"].iloc[0])
    rc = {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": COLORS["muted"],
        "axes.labelcolor": COLORS["ink"],
        "xtick.color": COLORS["ink"],
        "ytick.color": COLORS["ink"],
        "text.color": COLORS["ink"],
    }
    with plt.rc_context(rc):
        fig = plt.figure(figsize=(7.2, 8.4), facecolor=COLORS["paper"])
        outer = fig.add_gridspec(
            nrows,
            ncols,
            left=0.075,
            right=0.985,
            top=0.875,
            bottom=0.075,
            hspace=0.62,
            wspace=0.38,
        )
        ticks = [0.0, 0.5, 1.0]
        for index, model in enumerate(model_order):
            row_index, col_index = divmod(index, ncols)
            inner = outer[row_index, col_index].subgridspec(
                2, 1, height_ratios=[3.6, 1.0], hspace=0.05
            )
            ax = fig.add_subplot(inner[0])
            ax_hist = fig.add_subplot(inner[1])
            sub = (
                cal_oof[
                    (cal_oof["model"] == model)
                    & (cal_oof["calibrator"] == "platt")
                ]
                .sort_values(["row_id", "repeat", "fold"])
                .reset_index(drop=True)
            )
            y = sub["y_true"].to_numpy(dtype=int)
            p = sub["p_cal"].to_numpy(dtype=float)
            bins = reliability_bins(y, p, bins=10)
            color = COLORS["accent"] if model == "logreg" else COLORS["muted"]
            ax.plot(
                [0, 1], [0, 1], color=COLORS["diagonal"], lw=0.9,
                ls=(0, (3, 3)), zorder=1,
            )
            lower = (
                bins["observed_rate"].to_numpy()
                - bins["observed_low"].to_numpy()
            )
            upper = (
                bins["observed_high"].to_numpy()
                - bins["observed_rate"].to_numpy()
            )
            ax.errorbar(
                bins["mean_predicted"],
                bins["observed_rate"],
                yerr=[lower, upper],
                fmt="o-",
                color=color,
                ecolor=color,
                lw=1.0,
                markersize=3.2,
                capsize=1.6,
                elinewidth=0.8,
                zorder=3,
            )
            ax.set_xlim(-0.02, 1.02)
            ax.set_ylim(-0.02, 1.02)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xticks(ticks)
            ax.set_yticks(ticks)
            ax.tick_params(labelsize=5.8, length=1.8, pad=1.5)
            if row_index != nrows - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(
                    "Mean predicted probability", fontsize=6.2, labelpad=1.5
                )
            if col_index == 0:
                ax.set_ylabel(
                    "Observed proportion", fontsize=6.2, labelpad=2.0
                )
            ax.grid(color=COLORS["grid"], lw=0.4, zorder=0)
            for spine in ("top", "right"):
                ax.spines[spine].set_visible(False)
            for spine in ("left", "bottom"):
                ax.spines[spine].set_color("#B8C0CA")
            cal_row = platt_cal.loc[model]
            title = _wrap_label(REPORT_LABELS[model], width=19)
            ax.set_title(
                f"{title}\nBrier {float(cal_row['brier']):.3f} · "
                f"ECE {float(cal_row['ece_10bin']):.3f}",
                fontsize=5.9,
                loc="left",
                pad=2.5,
                color=COLORS["ink"],
            )
            ax_hist.hist(
                p,
                bins=np.linspace(0.0, 1.0, 21),
                color=COLORS["hist"],
                edgecolor="none",
            )
            ax_hist.set_xlim(-0.02, 1.02)
            ax_hist.set_yticks([])
            ax_hist.set_xticks(ticks)
            ax_hist.tick_params(axis="x", labelsize=5.2, length=1.5, pad=1.0)
            if row_index != nrows - 1:
                ax_hist.set_xticklabels([])
            for spine in ("top", "right", "left"):
                ax_hist.spines[spine].set_visible(False)
            ax_hist.spines["bottom"].set_color("#B8C0CA")
        fig.suptitle(
            "Stage 6h reliability after Platt calibration — 10 quantile bins, "
            "Wilson 95% intervals",
            x=0.075,
            y=0.955,
            ha="left",
            fontsize=8.2,
            fontweight="bold",
            color=COLORS["ink"],
        )
        fig.text(
            0.075,
            0.928,
            f"Pooled calibrated OOF ({n_rows} rows, {n_patients} patients); "
            "thin histogram under each panel = calibrated predicted-probability "
            "distribution.",
            ha="left",
            va="top",
            fontsize=6.2,
            color="#555555",
        )
        fig.savefig(
            path, dpi=220, facecolor=COLORS["paper"], bbox_inches="tight"
        )
        plt.close(fig)


def write_precise_csv(frame: pd.DataFrame, path: Path, format_spec: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, float_format=format_spec)


def write_oof_calibrated(cal_oof: pd.DataFrame, path: Path) -> None:
    write_precise_csv(cal_oof, path, "%.17g")


def write_report_csv(frame: pd.DataFrame, path: Path) -> None:
    write_precise_csv(frame, path, "%.15g")


def run_full_analysis() -> dict[str, pd.DataFrame]:
    started = time.perf_counter()
    print("Stage 6h: cross-fit post-hoc calibration of all 12 models", flush=True)
    oof = load_stage6g_oof()
    print(
        f"[input] stage6g_oof.csv: {len(oof):,} rows, "
        f"{oof['model'].nunique()} models, {oof['row_id'].nunique()} patients, "
        f"{oof['repeat'].nunique()} repeats",
        flush=True,
    )
    cal_oof = build_calibrated_oof(oof)
    write_oof_calibrated(cal_oof, REPORTS / "stage6h_oof_calibrated.csv")
    print(
        f"[calibrate] wrote stage6h_oof_calibrated.csv ({len(cal_oof):,} rows)",
        flush=True,
    )
    calibration = build_calibration_table(cal_oof)
    write_report_csv(calibration, REPORTS / "stage6h_calibration.csv")
    print(
        f"[calibration] wrote stage6h_calibration.csv ({len(calibration)} rows)",
        flush=True,
    )
    paired = build_paired_brier(cal_oof)
    write_report_csv(paired, REPORTS / "stage6h_paired_brier.csv")
    print(
        f"[paired] wrote stage6h_paired_brier.csv ({len(paired)} rows)",
        flush=True,
    )
    spread = build_spread(calibration)
    write_report_csv(spread, REPORTS / "stage6h_spread.csv")
    print(f"[spread] wrote stage6h_spread.csv ({len(spread)} rows)", flush=True)
    not_rescued = build_not_rescued(calibration)
    write_report_csv(not_rescued, REPORTS / "stage6h_not_rescued.csv")
    print(
        f"[not rescued] wrote stage6h_not_rescued.csv ({len(not_rescued)} rows)",
        flush=True,
    )
    ensure_dirs()
    plot_before_after(
        calibration, cal_oof, FIGURES / "stage6h_before_after.png"
    )
    plot_reliability_after(
        cal_oof, calibration, FIGURES / "stage6h_reliability_after.png"
    )
    print("[figures] wrote two Stage 6h PNG figures", flush=True)
    print(
        f"Stage 6h full run runtime: {time.perf_counter() - started:.2f}s",
        flush=True,
    )
    return {
        "oof": cal_oof,
        "calibration": calibration,
        "paired_brier": paired,
        "spread": spread,
        "not_rescued": not_rescued,
    }


def run_smoke() -> float:
    """Time one repeat in memory; write nothing."""
    started = time.perf_counter()
    print("Stage 6h smoke: one repeat, writes nothing", flush=True)
    oof = load_stage6g_oof()
    t_load = time.perf_counter() - started
    step = time.perf_counter()
    cal_repeat = build_calibrated_oof(oof, repeats=[0])
    t_calibrate = time.perf_counter() - step
    step = time.perf_counter()
    calibration = build_calibration_table(cal_repeat)
    t_calibration_table = time.perf_counter() - step
    step = time.perf_counter()
    paired = build_paired_brier(cal_repeat)
    t_paired = time.perf_counter() - step
    step = time.perf_counter()
    spread = build_spread(calibration)
    not_rescued = build_not_rescued(calibration)
    t_other = time.perf_counter() - step
    one_repeat = t_calibrate + t_calibration_table + t_paired + t_other
    projected = one_repeat * len(sorted(oof["repeat"].unique()))
    print(
        f"[smoke] timings: load={t_load:.2f}s, "
        f"calibrate_one_repeat={t_calibrate:.2f}s, "
        f"calibration_table_one_repeat={t_calibration_table:.2f}s, "
        f"paired_brier_one_repeat={t_paired:.2f}s, "
        f"other_reports_one_repeat={t_other:.2f}s",
        flush=True,
    )
    print(
        f"[smoke] one-repeat total={one_repeat:.2f}s; projected full run "
        f"({oof['repeat'].nunique()} repeats, linear scaling) = "
        f"{projected:.1f}s ({projected / 60.0:.2f} min); "
        f"smoke rows calibrated={len(cal_repeat):,}, calibration rows="
        f"{len(calibration)}, paired rows={len(paired)}, spread rows="
        f"{len(spread)}, not-rescued rows={len(not_rescued)}; no files written",
        flush=True,
    )
    if projected > 1200.0:
        print(
            "[smoke] projection exceeds ~20 min; stop and wait for go-ahead "
            "before the full run",
            flush=True,
        )
    else:
        print(
            "[smoke] projection is below ~20 min; full run may proceed",
            flush=True,
        )
    return float(projected)


def _read_report_csv(name: str) -> pd.DataFrame:
    path = REPORTS / name
    if not path.exists():
        raise RuntimeError(f"missing Stage 6h report: {path}")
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


def _fmt(value: object, digits: int = 3) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "NA"
    if not np.isfinite(number):
        return "NA"
    return f"{number:.{digits}f}"


def _fmt_ci(point: object, low: object, high: object, digits: int = 3) -> str:
    return (
        f"{_fmt(point, digits)} "
        f"[{_fmt(low, digits)}, {_fmt(high, digits)}]"
    )


def _as_bool(value: object) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return str(value).strip().lower() in {"true", "1", "1.0"}


def _fmt_boot_p(value: object, n_draws: object) -> str:
    try:
        number = float(value)
        draws = int(float(n_draws))
    except (TypeError, ValueError):
        return "NA"
    if not np.isfinite(number):
        return "NA"
    return format_p_value(number, draws)


def render_predeclare_section() -> str:
    return "\n".join(
        [
            "## Stage 6h - Cross-fit post-hoc calibration of all 12 models",
            "",
            "### Pre-declared questions (written before results were generated)",
            "",
            *QUESTIONS,
            "",
            "Q2, Q3 and all Brier comparisons are **secondary, exploratory**; "
            "Q3 is descriptive.",
            "",
            "### Caveat",
            "",
            CAVEAT_TEXT,
            "",
            "### Status",
            "",
            "Results not yet generated. This block will be regenerated from "
            "the Stage 6h CSVs after the analysis runs.",
        ]
    )


def render_readme_section() -> str:
    """Render the Stage 6h section; every result number is read from CSVs."""
    calibration = _read_report_csv("stage6h_calibration.csv")
    paired = _read_report_csv("stage6h_paired_brier.csv")
    spread = _read_report_csv("stage6h_spread.csv")
    not_rescued = _read_report_csv("stage6h_not_rescued.csv")
    cal_oof = _read_report_csv("stage6h_oof_calibrated.csv")
    if (
        calibration.empty
        or paired.empty
        or spread.empty
        or not_rescued.empty
        or cal_oof.empty
    ):
        raise RuntimeError("Stage 6h report tables are unexpectedly empty")

    n_models = int(calibration["model"].nunique())
    n_calibrators = int(calibration["calibrator"].nunique())
    n_rows = int(calibration["n"].iloc[0])
    n_patients = int(calibration["n_patients"].iloc[0])
    n_events = int(calibration["n_events"].iloc[0])
    prevalence = float(calibration["prevalence"].iloc[0])
    brier_no_skill = float(calibration["brier_no_skill"].iloc[0])
    n_repeats = int(cal_oof["repeat"].nunique())
    n_cal_folds = int(cal_oof["cal_fold"].nunique())
    n_calibrated_rows = int(len(cal_oof))
    n_input_rows = n_models * n_rows
    p_draws = int(paired["p_valid_draws"].iloc[0])
    valid_draws = int(paired["valid_draws"].iloc[0])
    n_comparisons = int(paired.groupby("calibrator").size().iloc[0])
    raw_floor = float(p_floor(p_draws))
    raw_floor_text = format_p_value(raw_floor, p_draws)
    holm_floor = raw_floor * n_comparisons
    model_order = list(dict.fromkeys(calibration["model"].astype(str)))
    model_labels = (
        calibration.drop_duplicates("model")
        .set_index("model")["model_label"]
        .to_dict()
    )

    lines: list[str] = [
        "## Stage 6h - Cross-fit post-hoc calibration of all 12 models",
        "",
        "Run: `.venv/Scripts/python.exe -m src.stage6h` "
        "(helpers: `--predeclare`, `--smoke`, `--write-readme`; "
        "`--strict-check` is reserved and not implemented or run).",
        "",
        "### Pre-declared questions (written before results were generated)",
        "",
        *QUESTIONS,
        "",
        "All Brier comparisons, Q2 and Q3 are **secondary, exploratory**; "
        "Q3 is descriptive.",
        "",
        "### Protocol",
        "",
        f"- Input: `reports/stage6g_oof.csv` with {n_input_rows:,} rows "
        f"({n_models} models x {n_rows} rows = {n_patients} patients x "
        f"{n_repeats} repeats; {n_events} event rows). The pooled OOF "
        f"prevalence is {prevalence:.6f}, so the no-skill Brier reference "
        f"prevalence x (1 - prevalence) is {brier_no_skill:.6f}.",
        f"- For each repeat `r` in 0..{n_repeats - 1}, the {n_patients} "
        f"patients are split into {n_cal_folds} calibration folds with "
        f"`StratifiedKFold({n_cal_folds}, shuffle=True, "
        f"random_state={SEED}+r)` on `y_true`; the same patient-to-fold "
        "assignment (`cal_fold`) is used for every model and calibrator. "
        "For each calibration fold `k` and model, the calibrator is fit on "
        "the OOF predictions of the other folds' patients in that repeat and "
        "applied to fold `k`. Every patient is calibrated exactly once per "
        "repeat per calibrator and never by a calibrator that saw that "
        "patient's row.",
        "- Calibrators, reported separately: `none` (raw, kept for reference); "
        "Platt (`LogisticRegression(C=1e6, solver=\"lbfgs\")` on "
        "`logit(clip(p, 1e-6, 1-1e-6))`); Isotonic "
        "(`IsotonicRegression(out_of_bounds=\"clip\", y_min=0, y_max=1)`). "
        f"`stage6h_oof_calibrated.csv` contains {n_calibrated_rows:,} rows "
        f"({n_models} models x {n_calibrators} calibrators x {n_rows} rows).",
        f"- **Caveat:** {CAVEAT_TEXT}",
        "- `--strict-check` is OFF by default and was not run. The flag is "
        "reserved only: if passed it prints "
        f"`{STRICT_CHECK_MESSAGE}` and exits non-zero; no nested refits were "
        "implemented.",
        "",
        "### Calibration metrics by model and calibrator",
        "",
        f"Pooled OOF calibration metrics; bootstrap 95% CIs use "
        f"{valid_draws:,} patient-cluster draws (seed {SEED}). Brier, "
        "calibration slope/intercept, ECE (10 equal-width bins), saturation "
        "share (p<0.01 or p>0.99), pooled ROC-AUC before and after, and "
        "distinct calibrated probability counts are all reported in "
        "`reports/stage6h_calibration.csv`; the table shows Brier [95% CI] "
        "and point values for the other metrics.",
        "",
    ]

    cal_rows: list[list[object]] = []
    for calibrator in CALIBRATORS:
        for model in model_order:
            subset = calibration[
                (calibration["calibrator"] == calibrator)
                & (calibration["model"] == model)
            ]
            if subset.empty:
                continue
            row = subset.iloc[0]
            cal_rows.append(
                [
                    row["calibrator_label"],
                    row["model_label"],
                    _fmt_ci(
                        row["brier"],
                        row["brier_ci_low"],
                        row["brier_ci_high"],
                        4,
                    ),
                    _fmt(row["calibration_slope"], 3),
                    _fmt(row["calibration_intercept"], 3),
                    _fmt(row["ece_10bin"], 3),
                    _fmt(row["saturation_rate"], 3),
                    f"{_fmt(row['roc_auc_before'], 3)} -> "
                    f"{_fmt(row['roc_auc_after'], 3)}",
                    f"{int(row['n_distinct_p_raw'])} -> "
                    f"{int(row['n_distinct_p_cal'])}",
                ]
            )
    lines.extend(
        [
            _markdown_table(
                [
                    "Calibrator",
                    "Model",
                    "Brier [95% CI]",
                    "Slope",
                    "Intercept",
                    "ECE",
                    "Saturation",
                    "ROC-AUC raw -> cal",
                    "Distinct p raw -> cal",
                ],
                cal_rows,
            ),
            "",
            f"Raw bootstrap p-values below use shared patient-bootstrap draws "
            f"({p_draws:,} draws); the two-sided resolution floor is "
            f"2/({p_draws}+1) = {raw_floor:.4f}, displayed as "
            f"`{raw_floor_text}`. Holm adjustment is over {n_comparisons} "
            f"comparisons within each calibrator; the Holm resolution floor is "
            f"{n_comparisons} x 2/({p_draws}+1) = {holm_floor:.4f}.",
            "",
            "### Q1 (primary) - Elastic-net Brier advantage vs LogReg",
            "",
            "All Brier differences are **secondary, exploratory** and are "
            "model minus LogReg calibrated the same way (negative favors the "
            "model).",
            "",
        ]
    )

    q1 = paired[paired["model"] == Q1_MODEL].copy()
    q1["_cal_rank"] = q1["calibrator"].map(
        {cal: idx for idx, cal in enumerate(CALIBRATORS)}
    )
    q1 = q1.sort_values("_cal_rank")
    q1_rows: list[list[object]] = []
    q1_answer_parts: list[str] = []
    for _, row in q1.iterrows():
        difference = float(row["difference"])
        ci_low = float(row["ci_low"])
        ci_high = float(row["ci_high"])
        label = str(row["calibrator_label"])
        verdict_holm = str(row["verdict_holm"])
        q1_rows.append(
            [
                label,
                _fmt_ci(difference, ci_low, ci_high, 4),
                _fmt_boot_p(row["bootstrap_p"], row["p_valid_draws"]),
                _fmt(row["bootstrap_p_holm"], 4),
                verdict_holm,
            ]
        )
        if (
            str(row["calibrator"]) == "none"
            and verdict_holm == "lower Brier than LogReg"
        ):
            q1_answer_parts.append(
                f"{label} reference: before calibration the advantage is "
                f"clear (difference {_fmt(difference, 4)}, 95% CI "
                f"{_fmt(ci_low, 4)} to {_fmt(ci_high, 4)}, clear after Holm)"
            )
        elif verdict_holm == "lower Brier than LogReg":
            q1_answer_parts.append(
                f"{label}: the advantage persists (difference "
                f"{_fmt(difference, 4)}, 95% CI {_fmt(ci_low, 4)} to "
                f"{_fmt(ci_high, 4)}, clear after Holm)"
            )
        elif verdict_holm == "higher Brier than LogReg":
            q1_answer_parts.append(
                f"{label}: elastic-net now has higher Brier (difference "
                f"{_fmt(difference, 4)}, 95% CI {_fmt(ci_low, 4)} to "
                f"{_fmt(ci_high, 4)}, clear after Holm)"
            )
        elif difference < 0:
            if np.isfinite(ci_low) and ci_low <= 0.0 <= ci_high:
                q1_answer_parts.append(
                    f"{label}: the point estimate still favors elastic-net "
                    f"(difference {_fmt(difference, 4)}) but the 95% CI "
                    "includes 0, so the advantage is not clear"
                )
            else:
                q1_answer_parts.append(
                    f"{label}: the point estimate still favors elastic-net "
                    f"(difference {_fmt(difference, 4)}) but it is not clear "
                    "after Holm"
                )
        else:
            q1_answer_parts.append(
                f"{label}: elastic-net does not have lower Brier (difference "
                f"{_fmt(difference, 4)}, 95% CI {_fmt(ci_low, 4)} to "
                f"{_fmt(ci_high, 4)})"
            )
    calibrated_verdicts = {
        str(row["calibrator"]): str(row["verdict_holm"])
        for _, row in q1.iterrows()
        if str(row["calibrator"]) in {"platt", "isotonic"}
    }
    clear_lower = [
        CALIBRATOR_LABELS[cal]
        for cal in ("platt", "isotonic")
        if calibrated_verdicts.get(cal) == "lower Brier than LogReg"
    ]
    if not clear_lower:
        q1_summary = (
            "after calibration, the Brier advantage does not persist as a "
            "clear difference after Holm adjustment under either Platt or "
            "isotonic calibration"
        )
    elif len(clear_lower) == 2:
        q1_summary = (
            "after calibration, the Brier advantage persists as a clear "
            "difference after Holm adjustment under both Platt and isotonic "
            "calibration"
        )
    else:
        q1_summary = (
            "after calibration, the Brier advantage persists as a clear "
            "difference after Holm adjustment only under "
            f"{clear_lower[0]} calibration"
        )
    lines.extend(
        [
            _markdown_table(
                [
                    "Calibrator",
                    "Brier diff vs LogReg [95% CI]",
                    "Raw bootstrap p",
                    "Holm p",
                    "Holm verdict",
                ],
                q1_rows,
            ),
            "",
            f"Q1 answer: {q1_summary}. "
            + "; ".join(q1_answer_parts)
            + ".",
            "",
            "### Q2 (secondary, exploratory) - Brier spread across the "
            "ten AUC-tied models",
            "",
            "The pre-declared ten-model family is `logreg, random_forest, "
            "xgboost, svm, lightgbm, stack, knn, mlp_v2, elasticnet, ebm`. "
            "gnb and mlp v1 are excluded from this family because they are "
            "clearly worse on AUC.",
            "",
        ]
    )
    spread_rows: list[list[object]] = []
    spread_rank = {cal: idx for idx, cal in enumerate(CALIBRATORS)}
    spread_sorted = spread.copy()
    spread_sorted["_rank"] = spread_sorted["calibrator"].map(spread_rank)
    spread_sorted = spread_sorted.sort_values("_rank")
    for _, row in spread_sorted.iterrows():
        spread_rows.append(
            [
                row["calibrator_label"],
                int(row["n_models"]),
                _fmt(row["min_brier"], 4),
                _fmt(row["max_brier"], 4),
                _fmt(row["max_minus_min"], 4),
                _fmt(row["sd_brier"], 4),
                row["excluded_models"],
            ]
        )
    spread_by = spread.set_index("calibrator")
    raw_spread = spread_by.loc["none"]
    raw_range = float(raw_spread["max_minus_min"])
    raw_sd = float(raw_spread["sd_brier"])
    change_parts: list[str] = []
    range_shrink_all = True
    sd_shrink_all = True
    for cal in ("platt", "isotonic"):
        row = spread_by.loc[cal]
        label = str(row["calibrator_label"])
        current_range = float(row["max_minus_min"])
        current_sd = float(row["sd_brier"])
        range_shrinks = current_range < raw_range
        sd_shrinks = current_sd < raw_sd
        range_shrink_all = range_shrink_all and range_shrinks
        sd_shrink_all = sd_shrink_all and sd_shrinks
        change_parts.append(
            f"{label}: max-min {_fmt(raw_range, 4)} -> "
            f"{_fmt(current_range, 4)} ("
            f"{'shrinks' if range_shrinks else 'does not shrink'}); SD "
            f"{_fmt(raw_sd, 4)} -> {_fmt(current_sd, 4)} ("
            f"{'shrinks' if sd_shrinks else 'does not shrink'})"
        )
    excluded_list = str(spread.iloc[0]["excluded_models"]).split(",")
    lines.extend(
        [
            _markdown_table(
                [
                    "Calibrator",
                    "n models",
                    "Min Brier",
                    "Max Brier",
                    "Max-min",
                    "SD",
                    "Excluded",
                ],
                spread_rows,
            ),
            "",
            "Q2 answer: relative to raw, the max-min Brier spread "
            f"{'shrinks' if range_shrink_all else 'does not shrink'} under "
            "both Platt and isotonic calibration, and the SD "
            f"{'shrinks' if sd_shrink_all else 'does not shrink'} under both. "
            + "; ".join(change_parts)
            + f". Excluded models: {', '.join(excluded_list)} (clearly worse "
            "on AUC). Q2 is secondary, exploratory.",
            "",
            "### Q3 (descriptive; secondary, exploratory) - Which models are "
            "NOT rescued?",
            "",
            f"Pre-declared rule: {str(not_rescued['rule'].iloc[0])}. "
            "This rule and its thresholds are fixed and were not changed "
            "after seeing results; Q3 is secondary, exploratory.",
            "",
        ]
    )

    after = not_rescued[
        not_rescued["calibrator"].isin(["platt", "isotonic"])
    ].copy()
    flagged = after[after["not_rescued"].map(_as_bool)].copy()
    flagged["_cal_rank"] = flagged["calibrator"].map(spread_rank)
    flagged["_model_rank"] = flagged["model"].map(
        {model: idx for idx, model in enumerate(model_order)}
    )
    flagged = flagged.sort_values(["_cal_rank", "_model_rank"])
    q3_counts: list[str] = []
    for cal in ("platt", "isotonic"):
        subset = flagged[flagged["calibrator"] == cal]
        label = CALIBRATOR_LABELS[cal]
        if subset.empty:
            q3_counts.append(f"{label}: none")
        else:
            names = "; ".join(
                f"{row['model_label']} ({row['reason']})"
                for _, row in subset.iterrows()
            )
            q3_counts.append(
                f"{label}: {len(subset)} model(s) not rescued - {names}"
            )
    lines.extend(
        [
            "Q3 answer: " + "; ".join(q3_counts) + ".",
            "",
        ]
    )
    if flagged.empty:
        lines.extend(
            [
                "No model under Platt or isotonic calibration meets the "
                "pre-declared not-rescued rule.",
                "",
            ]
        )
    else:
        q3_rows: list[list[object]] = [
            [
                row["calibrator_label"],
                row["model_label"],
                _fmt(row["ece_10bin"], 3),
                _fmt(row["saturation_rate"], 3),
                str(row["not_rescued"]),
                row["reason"] if str(row["reason"]).strip() else "none",
            ]
            for _, row in flagged.iterrows()
        ]
        lines.extend(
            [
                _markdown_table(
                    [
                        "Calibrator",
                        "Model",
                        "ECE",
                        "Saturation",
                        "Not rescued",
                        "Reason",
                    ],
                    q3_rows,
                ),
                "",
                "Full model x calibrator flags (including raw reference) are "
                "in `reports/stage6h_not_rescued.csv`.",
                "",
            ]
        )

    lines.extend(
        [
            "### Limitations",
            "",
            f"- **Cross-fitted post-hoc recalibration, not fully nested "
            f"calibration:** {CAVEAT_TEXT}",
            "- The OOF rows reuse the same 303 patients across 5 repeats and "
            "25 outer folds; patient-cluster bootstraps account for within-"
            "patient correlation but do not create a new external sample. "
            "External validation is still required.",
            "- Platt and isotonic calibrators use fixed settings (Platt "
            "`C=1e6`; default isotonic); they were not tuned, and calibration "
            "quality was not an inner-CV selection criterion. All Brier "
            "comparisons, Q2 and Q3 are secondary, exploratory.",
            "- gnb and mlp v1 are excluded from the Q2 spread family by the "
            "pre-declared rule because they are clearly worse on AUC; their "
            "calibration results are still reported in the full tables.",
            "- `--strict-check` is reserved only; strict nested refits were "
            "not implemented and not run.",
            "- No new data were collected; this is a re-analysis of the same "
            f"{n_patients} ZAS patients.",
            "",
            "### Outputs",
            "",
            "- `reports/stage6h_oof_calibrated.csv` - cross-fitted calibrated "
            "OOF rows (`model, calibrator, row_id, repeat, fold, cal_fold, "
            "y_true, p_raw, p_cal`).",
            "- `reports/stage6h_calibration.csv` - per model x calibrator "
            "calibration metrics and patient-bootstrap 95% CIs.",
            "- `reports/stage6h_paired_brier.csv` - paired Brier differences "
            "vs LogReg by calibrator, Holm-adjusted; Q1 rows flagged.",
            "- `reports/stage6h_spread.csv` - Q2 Brier spread across the "
            "ten-model family.",
            "- `reports/stage6h_not_rescued.csv` - Q3 pre-declared rule flags "
            "per model x calibrator.",
            "- `figures/stage6h_before_after.png` - Brier dumbbell before and "
            "after Platt/isotonic calibration with the no-skill line.",
            "- `figures/stage6h_reliability_after.png` - Platt-calibrated "
            "reliability panels with thin predicted-probability histograms.",
            "",
            "Tests recompute the tables from `stage6h_oof_calibrated.csv`; "
            "figures use one blue accent for LogReg and no red.",
        ]
    )
    return "\n".join(lines)


def write_readme_block(section: str) -> None:
    """Insert or replace only the Stage 6h block in README.md."""
    raw = README_PATH.read_bytes()
    newline = "\r\n" if b"\r\n" in raw else "\n"
    text = raw.decode("utf-8").replace("\r\n", "\n")
    block = f"{STAGE6H_START}\n{section.strip()}\n{STAGE6H_END}"
    if STAGE6H_START in text or STAGE6H_END in text:
        if STAGE6H_START not in text or STAGE6H_END not in text:
            raise RuntimeError("README has only one Stage 6h marker")
        before, remainder = text.split(STAGE6H_START, 1)
        _, after = remainder.split(STAGE6H_END, 1)
        updated = before.rstrip("\n") + "\n\n" + block
        after_clean = after.lstrip("\n")
        if after_clean:
            updated += "\n\n" + after_clean
        if not updated.endswith("\n"):
            updated += "\n"
    else:
        marker = "## Reproducibility"
        index = text.find(marker)
        if index < 0:
            raise RuntimeError(
                f"cannot locate {marker!r} in {README_PATH} to insert Stage 6h"
            )
        before = text[:index].rstrip("\n")
        after = text[index:]
        updated = before + "\n\n" + block + "\n\n" + after
        if not updated.endswith("\n"):
            updated += "\n"
    README_PATH.write_bytes(updated.replace("\n", newline).encode("utf-8"))
    print(
        f"[readme] wrote Stage 6h section to {README_PATH} "
        f"({len(section.strip().splitlines())} lines)",
        flush=True,
    )


def write_predeclare_section() -> None:
    write_readme_block(render_predeclare_section())


def write_readme_section() -> None:
    write_readme_block(render_readme_section())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Stage 6h: cross-fit post-hoc calibration of all Stage 6g models."
        )
    )
    parser.add_argument(
        "--predeclare",
        action="store_true",
        help="write only the pre-declared questions to the README block",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="time one repeat in memory; write nothing",
    )
    parser.add_argument(
        "--write-readme",
        action="store_true",
        help="regenerate the Stage 6h README section from the report CSVs",
    )
    parser.add_argument(
        "--strict-check",
        action="store_true",
        help="reserved; not implemented and not run (off by default)",
    )
    args = parser.parse_args(argv)
    check_data_hashes()
    if args.strict_check:
        print(STRICT_CHECK_MESSAGE, file=sys.stderr, flush=True)
        return 2
    if args.predeclare:
        write_predeclare_section()
        return 0
    if args.smoke:
        run_smoke()
        return 0
    if args.write_readme:
        write_readme_section()
        return 0
    run_full_analysis()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())



