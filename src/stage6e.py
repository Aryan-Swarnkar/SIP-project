"""Stage 6e: calibration, cost, honest tiers, uncertainty and subgroups."""

from __future__ import annotations

import argparse
import math
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from src.cv import INNER_SPLITS, PARAM_GRIDS, SEED, build_pipeline
from src.shared import SharedFeatureBuilder
from src.stage6_common import (
    ALPHA,
    DOMAIN_ORDER,
    FIGURES,
    N_BOOTSTRAP,
    REPORTS,
    calibration_slope_intercept,
    check_data_hashes,
    compute_metrics,
    conformal_qhat,
    conformal_set,
    ece,
    ensure_dirs,
    feature_groups,
    fmt,
    load_hd,
    load_zas,
    logit,
    outer_splits,
    patient_bootstrap_indices,
    print_summary,
    print_table,
    reliability_bins,
    select_tier_pair,
    set_d_columns,
    tier_stats,
    wilson_interval,
    write_csv,
)

REPEAT = 0
N_INTERVAL_BOOTSTRAP = 200
LOCAL_CALIBRATION_FRACTION = 0.20
N_LOCAL_REPEATS = 200
PRIMARY_MODEL = "logreg_stage5_isotonic"


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------


def load_oof_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    stage5 = pd.read_csv(REPORTS / "stage5_oof.csv")
    stage2 = pd.read_csv(REPORTS / "oof_predictions.csv")
    return stage5, stage2


def raw_variants(stage2: pd.DataFrame) -> dict[str, pd.DataFrame]:
    variants = {}
    for model in ("logreg", "random_forest", "xgboost"):
        frame = stage2[
            (stage2["feature_set"] == "D_all") & (stage2["model"] == model)
        ][["row_id", "repeat", "fold", "y_true", "y_prob"]].copy()
        frame = frame.rename(columns={"y_prob": "p"}).reset_index(drop=True)
        variants[f"{model}_raw"] = frame
    return variants


def crossfit_isotonic(frame: pd.DataFrame) -> np.ndarray:
    patients = frame.groupby("row_id", as_index=False).agg(y=("y_true", "first"))
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    calibrated = np.full(len(frame), np.nan)
    for train_position, test_position in splitter.split(patients, patients["y"]):
        train_ids = set(patients["row_id"].iloc[train_position])
        test_ids = set(patients["row_id"].iloc[test_position])
        train = frame[frame["row_id"].isin(train_ids)]
        test_mask = frame["row_id"].isin(test_ids)
        isotonic = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        isotonic.fit(train["p"], train["y_true"])
        calibrated[test_mask.to_numpy()] = isotonic.predict(frame.loc[test_mask, "p"])
    if np.isnan(calibrated).any():
        raise RuntimeError("cross-fitted isotonic left missing values")
    return np.clip(calibrated, 0.0, 1.0)


def calibration_variants(stage5: pd.DataFrame, stage2: pd.DataFrame) -> dict[str, pd.DataFrame]:
    variants = raw_variants(stage2)
    primary = stage5[
        ["row_id", "repeat", "fold", "y_true", "p_calibrated"]
    ].rename(columns={"p_calibrated": "p"})
    variants[PRIMARY_MODEL] = primary.reset_index(drop=True)
    for name in ("logreg", "random_forest", "xgboost"):
        frame = variants[f"{name}_raw"].copy()
        frame["p"] = crossfit_isotonic(frame)
        variants[f"{name}_crossfit_isotonic"] = frame
    return variants


def metric_ci(
    y: np.ndarray,
    p: np.ndarray,
    patient_ids: np.ndarray,
    function,
    n_boot: int = 500,
    seed: int = SEED,
) -> tuple[float, float, float, int]:
    point = float(function(y, p))
    draws = patient_bootstrap_indices(patient_ids, n_boot=n_boot, seed=seed)
    values = []
    for index in draws:
        yy = y[index]
        if len(np.unique(yy)) < 2 or not np.all(np.isfinite(p[index])):
            continue
        try:
            value = float(function(yy, p[index]))
        except Exception:
            continue
        if np.isfinite(value):
            values.append(value)
    if len(values) < max(100, int(0.5 * n_boot)):
        return point, float("nan"), float("nan"), len(values)
    low, high = np.percentile(values, [2.5, 97.5])
    return point, float(low), float(high), len(values)


def build_calibration_tables(variants: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    reliability_rows = []
    for name, frame in variants.items():
        y = frame["y_true"].to_numpy(dtype=int)
        p = frame["p"].to_numpy(dtype=float)
        ids = frame["row_id"].to_numpy()
        boundary_share = float(np.mean((p <= 1e-9) | (p >= 1.0 - 1e-9)))
        note = (
            f"{boundary_share:.1%} of risks are exactly 0 or 1; the slope is unstable"
            if boundary_share > 0.10
            else ""
        )
        functions = {
            "calibration_slope": lambda yy, pp: calibration_slope_intercept(yy, pp)[0],
            "calibration_intercept": lambda yy, pp: calibration_slope_intercept(yy, pp)[1],
            "brier": lambda yy, pp: float(np.mean((pp - yy) ** 2)),
            "ece_equal_width": lambda yy, pp: ece(yy, pp, bins=10, quantile=False),
            "ece_quantile": lambda yy, pp: ece(yy, pp, bins=10, quantile=True),
        }
        for metric, function in functions.items():
            value, low, high, valid = metric_ci(y, p, ids, function)
            rows.append(
                {
                    "variant": name,
                    "n_rows": len(frame),
                    "metric": metric,
                    "value": value,
                    "ci_low": low,
                    "ci_high": high,
                    "valid_draws": valid,
                    "boundary_share": boundary_share,
                    "note": note,
                }
            )
        bins = reliability_bins(y, p, bins=10)
        for _, row in bins.iterrows():
            reliability_rows.append({"variant": name, **row.to_dict()})
    return pd.DataFrame(rows), pd.DataFrame(reliability_rows)


def confusion_rates(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, float]:
    predicted = p >= threshold
    positive = y == 1
    tp = int(np.sum(predicted & positive))
    fn = int(np.sum(~predicted & positive))
    tn = int(np.sum(~predicted & ~positive))
    fp = int(np.sum(predicted & ~positive))
    total = len(y)
    return {
        "tp": tp,
        "fn": fn,
        "tn": tn,
        "fp": fp,
        "sensitivity": tp / (tp + fn) if (tp + fn) else float("nan"),
        "specificity": tn / (tn + fp) if (tn + fp) else float("nan"),
        "ppv": tp / (tp + fp) if (tp + fp) else float("nan"),
        "npv": tn / (tn + fn) if (tn + fn) else float("nan"),
        "accuracy": (tp + tn) / total,
        "fpr": fp / (fp + tn) if (fp + tn) else float("nan"),
        "fnr": fn / (fn + tp) if (fn + tp) else float("nan"),
    }


def bootstrap_confusion(
    y: np.ndarray, p: np.ndarray, threshold: float, patient_ids: np.ndarray, n_boot: int = 1000
) -> tuple[dict, pd.DataFrame]:
    point = confusion_rates(y, p, threshold)
    draws = patient_bootstrap_indices(patient_ids, n_boot=n_boot, seed=SEED)
    rows = []
    for metric in ("sensitivity", "specificity", "ppv", "npv", "accuracy", "fpr", "fnr"):
        values = []
        for index in draws:
            result = confusion_rates(y[index], p[index], threshold)
            if np.isfinite(result[metric]):
                values.append(result[metric])
        if len(values) < 100:
            rows.append(
                {"metric": metric, "value": point[metric], "ci_low": float("nan"), "ci_high": float("nan")}
            )
            continue
        low, high = np.percentile(values, [2.5, 97.5])
        rows.append(
            {"metric": metric, "value": point[metric], "ci_low": float(low), "ci_high": float(high)}
        )
    return point, pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Cost-sensitive threshold
# ---------------------------------------------------------------------------


def expected_cost(y: np.ndarray, p: np.ndarray, threshold: float, fn_cost: float = 5.0) -> float:
    predicted = p >= threshold
    positive = y == 1
    fn = int(np.sum(~predicted & positive))
    fp = int(np.sum(predicted & ~positive))
    return fn_cost * fn + fp


def select_cost_threshold(y: np.ndarray, p: np.ndarray, fn_cost: float = 5.0) -> tuple[float, float]:
    candidates = np.unique(np.concatenate([p, [0.0, 0.5, 1.0]]))
    best_threshold = 0.5
    best_cost = expected_cost(y, p, 0.5, fn_cost)
    for threshold in candidates:
        cost = expected_cost(y, p, threshold, fn_cost)
        if cost < best_cost:
            best_cost = cost
            best_threshold = float(threshold)
    return float(best_threshold), float(best_cost / len(y))


def cost_table(patient: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    import yaml

    tiers = yaml.safe_load((Path("configs") / "tiers.yaml").read_text(encoding="utf-8"))
    low_cutoff = float(tiers["low_cutoff"])
    high_cutoff = float(tiers["high_cutoff"])
    y = patient["y"].to_numpy(dtype=int)
    p = patient["p"].to_numpy(dtype=float)
    ids = patient["row_id"].to_numpy()
    optimum, optimum_cost = select_cost_threshold(y, p)
    rows = []
    for label, threshold in (
        ("default_0.5", 0.5),
        ("low_cutoff", low_cutoff),
        ("high_cutoff", high_cutoff),
        ("cost_optimal", optimum),
    ):
        result = confusion_rates(y, p, threshold)
        rows.append(
            {
                "threshold_label": label,
                "threshold": threshold,
                "expected_cost_per_patient": expected_cost(y, p, threshold) / len(y),
                **result,
            }
        )
    table = pd.DataFrame(rows)
    # Bootstrap threshold stability.
    draws = patient_bootstrap_indices(ids, n_boot=1000, seed=SEED)
    thresholds = []
    for index in draws:
        if len(np.unique(y[index])) < 2:
            continue
        threshold, _ = select_cost_threshold(y[index], p[index])
        thresholds.append(threshold)
    stability = pd.DataFrame(
        {
            "n_boot": [len(thresholds)],
            "threshold_low": [float(np.percentile(thresholds, 2.5))],
            "threshold_high": [float(np.percentile(thresholds, 97.5))],
            "share_below_0.5": [float(np.mean(np.asarray(thresholds) < 0.5))],
        }
    )
    # Honest rotating evaluation: choose the threshold on 4/5, apply to 1/5.
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    honest_predictions = np.zeros(len(patient), dtype=int)
    honest_thresholds = []
    for train_position, test_position in splitter.split(patient, y):
        threshold, _ = select_cost_threshold(y[train_position], p[train_position])
        honest_thresholds.append(threshold)
        honest_predictions[test_position] = (p[test_position] >= threshold).astype(int)
    honest_fn = int(np.sum((honest_predictions == 0) & (y == 1)))
    honest_fp = int(np.sum((honest_predictions == 1) & (y == 0)))
    honest_cost = (5.0 * honest_fn + honest_fp) / len(y)
    cost_draws = patient_bootstrap_indices(ids, n_boot=1000, seed=SEED)
    honest_boot = []
    for index in cost_draws:
        fn = int(np.sum((honest_predictions[index] == 0) & (y[index] == 1)))
        fp = int(np.sum((honest_predictions[index] == 1) & (y[index] == 0)))
        honest_boot.append((5.0 * fn + fp) / len(index))
    honest = pd.DataFrame(
        {
            "evaluation": ["rotating_honest"],
            "expected_cost_per_patient": [honest_cost],
            "ci_low": [float(np.percentile(honest_boot, 2.5))],
            "ci_high": [float(np.percentile(honest_boot, 97.5))],
            "thresholds": [", ".join(f"{value:.3f}" for value in honest_thresholds)],
        }
    )
    return table, stability, honest


# ---------------------------------------------------------------------------
# Honest rotating tiers
# ---------------------------------------------------------------------------


def honest_tiers(patient: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []
    fold_rows = []
    for fold, (train_position, test_position) in enumerate(splitter.split(patient, patient["y"])):
        train = patient.iloc[train_position]
        test = patient.iloc[test_position]
        low_cutoff, high_cutoff, method = select_tier_pair(train)
        fold_rows.append(
            {
                "fold": fold,
                "low_cutoff": low_cutoff,
                "high_cutoff": high_cutoff,
                "method": method,
                "train_n": len(train),
                "test_n": len(test),
            }
        )
        for _, row in test.iterrows():
            if row["p"] < low_cutoff:
                tier = "Low"
            elif row["p"] >= high_cutoff:
                tier = "High"
            else:
                tier = "Moderate"
            rows.append({"row_id": int(row["row_id"]), "tier": tier, "y": int(row["y"]), "p": float(row["p"])})
    held_out = pd.DataFrame(rows)
    summary = []
    for tier in ("Low", "Moderate", "High"):
        subset = held_out[held_out["tier"] == tier]
        n = len(subset)
        events = int(subset["y"].sum())
        low, high = wilson_interval(events, n)
        summary.append(
            {
                "source": "rotating_honest",
                "tier": tier,
                "n": n,
                "n_events": events,
                "observed_rate": events / n if n else float("nan"),
                "ci_low": low,
                "ci_high": high,
                "mean_predicted": float(subset["p"].mean()) if n else float("nan"),
            }
        )
    low_tier = held_out[held_out["tier"] == "Low"]
    negatives = int((low_tier["y"] == 0).sum())
    low_w, high_w = wilson_interval(negatives, len(low_tier))
    summary.append(
        {
            "source": "rotating_honest",
            "tier": "Low_NPV",
            "n": len(low_tier),
            "n_events": negatives,
            "observed_rate": negatives / len(low_tier) if len(low_tier) else float("nan"),
            "ci_low": low_w,
            "ci_high": high_w,
            "mean_predicted": float("nan"),
        }
    )
    # In-sample comparison from the saved configuration.
    import yaml

    tiers = yaml.safe_load((Path("configs") / "tiers.yaml").read_text(encoding="utf-8"))
    for tier in ("Low", "Moderate", "High"):
        subset = patient[patient["tier"] == tier]
        events = int(subset["y"].sum())
        low, high = wilson_interval(events, len(subset))
        summary.append(
            {
                "source": "in_sample",
                "tier": tier,
                "n": len(subset),
                "n_events": events,
                "observed_rate": events / len(subset) if len(subset) else float("nan"),
                "ci_low": low,
                "ci_high": high,
                "mean_predicted": float(subset["p"].mean()) if len(subset) else float("nan"),
            }
        )
    return pd.DataFrame(summary), pd.DataFrame(fold_rows)


# ---------------------------------------------------------------------------
# Per-patient risk intervals
# ---------------------------------------------------------------------------


def build_intervals(
    X: pd.DataFrame,
    y: pd.Series,
    patient: pd.DataFrame,
    n_boot: int = N_INTERVAL_BOOTSTRAP,
    min_valid: int = 100,
) -> pd.DataFrame:
    stage5 = pd.read_csv(REPORTS / "stage5_oof.csv")
    repeat0 = stage5[stage5["repeat"] == REPEAT].set_index("row_id")
    splits = outer_splits(X, y)[:5]  # repeat 0
    intervals = []
    interval_rows = []
    rng = np.random.default_rng(SEED)
    for split_index, (train_index, test_index) in enumerate(splits):
        fit_index, calibration_index = train_test_split(
            train_index,
            test_size=0.25,
            stratify=y.iloc[train_index],
            random_state=SEED + split_index,
        )
        search = GridSearchCV(
            build_pipeline("logreg", X),
            PARAM_GRIDS["logreg"],
            scoring="roc_auc",
            cv=StratifiedKFold(n_splits=INNER_SPLITS, shuffle=True, random_state=SEED),
            refit=True,
            n_jobs=1,
            error_score="raise",
        )
        search.fit(X.iloc[fit_index], y.iloc[fit_index])
        best_c = float(search.best_params_["model__C"])
        p_calibration = search.best_estimator_.predict_proba(X.iloc[calibration_index])[:, 1]
        y_calibration = y.iloc[calibration_index].to_numpy(dtype=int)
        isotonic = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        isotonic.fit(p_calibration, y_calibration)
        point = isotonic.predict(search.best_estimator_.predict_proba(X.iloc[test_index])[:, 1])
        draws = np.empty((n_boot, len(test_index)))
        valid = 0
        for draw in range(n_boot):
            sample = rng.choice(fit_index, size=len(fit_index), replace=True)
            if len(np.unique(y.iloc[sample])) < 2:
                continue
            pipeline = build_pipeline("logreg", X)
            pipeline.set_params(model__C=best_c)
            pipeline.fit(X.iloc[sample], y.iloc[sample])
            p_cal = pipeline.predict_proba(X.iloc[calibration_index])[:, 1]
            if len(np.unique(p_cal)) < 2:
                continue
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
            iso.fit(p_cal, y_calibration)
            draws[valid] = iso.predict(pipeline.predict_proba(X.iloc[test_index])[:, 1])
            valid += 1
        draws = draws[:valid]
        if valid < min_valid:
            raise RuntimeError(f"fold {split_index}: only {valid} valid interval draws")
        low = np.percentile(draws, 2.5, axis=0)
        high = np.percentile(draws, 97.5, axis=0)
        for position, row_id in enumerate(X.index[test_index]):
            intervals.append(
                {
                    "row_id": int(row_id),
                    "repeat": REPEAT,
                    "fold": split_index,
                    "point": float(point[position]),
                    "interval_low": float(max(0.0, low[position])),
                    "interval_high": float(min(1.0, high[position])),
                }
            )
            interval_rows.append(
                {
                    "row_id": int(row_id),
                    "fold": split_index,
                    "n_bootstrap": valid,
                    "best_c": best_c,
                }
            )
        print(f"[intervals] fold {split_index + 1}/5 done ({valid} draws)", flush=True)
    table = pd.DataFrame(intervals).sort_values("row_id", ignore_index=True)
    table["interval_width"] = table["interval_high"] - table["interval_low"]
    table["interval_width_mean"] = table["interval_width"]
    table["point_in_interval"] = (table["point"] >= table["interval_low"]) & (
        table["point"] <= table["interval_high"]
    )
    table = table.merge(
        patient[["row_id", "tier", "uncertain"]], on="row_id", how="left", validate="one_to_one"
    )
    table["wide"] = table["interval_width"] > table["interval_width"].quantile(0.75)
    return table


def interval_analysis(intervals: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for tier in ("Low", "Moderate", "High", "All"):
        subset = intervals if tier == "All" else intervals[intervals["tier"] == tier]
        widths = subset["interval_width"].to_numpy(dtype=float)
        draws = patient_bootstrap_indices(subset["row_id"].to_numpy(), n_boot=1000, seed=SEED)
        boot = [float(np.mean(widths[index])) for index in draws]
        low, high = np.percentile(boot, [2.5, 97.5])
        rows.append(
            {
                "group": tier,
                "n": len(subset),
                "mean_width": float(np.mean(widths)),
                "ci_low": float(low),
                "ci_high": float(high),
                "point_in_interval_share": float(subset["point_in_interval"].mean()),
            }
        )
    table = pd.DataFrame(rows)
    wide = intervals["wide"].to_numpy()
    uncertain = intervals["uncertain"].to_numpy()
    a = int(np.sum(wide & uncertain))
    b = int(np.sum(wide & ~uncertain))
    c = int(np.sum(~wide & uncertain))
    d = int(np.sum(~wide & ~uncertain))
    odds_ratio = ((a + 0.5) * (d + 0.5)) / ((b + 0.5) * (c + 0.5))
    table["wide_vs_uncertain_2x2"] = f"{a},{b},{c},{d}"
    table["odds_ratio"] = odds_ratio
    return table


# ---------------------------------------------------------------------------
# Conformal coverage by site
# ---------------------------------------------------------------------------


def shared_pipeline(include_stt: bool) -> Pipeline:
    return Pipeline(
        [
            ("shared", SharedFeatureBuilder(include_stt=include_stt)),
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    l1_ratio=0.0,
                    solver="lbfgs",
                    max_iter=5000,
                    random_state=SEED,
                ),
            ),
        ]
    )


def fit_shared_search(X: pd.DataFrame, y: pd.Series, include_stt: bool) -> GridSearchCV:
    search = GridSearchCV(
        shared_pipeline(include_stt),
        PARAM_GRIDS["logreg"],
        scoring="roc_auc",
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED),
        refit=True,
        n_jobs=1,
        error_score="raise",
    )
    search.fit(X, y)
    return search


def _coverage(y: np.ndarray, p: np.ndarray, q_hat: float) -> tuple[float, float, float, float]:
    sets, _ = conformal_set(p, q_hat)
    covered = np.zeros(len(y), dtype=bool)
    for index, (label, true) in enumerate(zip(sets, y)):
        covered[index] = label == "both" or (label == "CAD" and true == 1) or (
            label == "Normal" and true == 0
        )
    coverage = float(covered.mean())
    low, high = wilson_interval(int(covered.sum()), len(y))
    set_size = float(np.mean([2 if label == "both" else (0 if label == "empty" else 1) for label in sets]))
    return coverage, low, high, set_size


def conformal_site_table(
    X_zas: pd.DataFrame, y_zas: pd.Series, X_hd: pd.DataFrame, y_hd: pd.Series, site_hd: pd.Series
) -> pd.DataFrame:
    proper_index, calibration_index = train_test_split(
        np.arange(len(X_zas)),
        test_size=0.3,
        stratify=y_zas.to_numpy(),
        random_state=SEED,
    )
    rows = []
    rng = np.random.default_rng(SEED)
    for feature_label, include_stt in (("core5_stt", True), ("core5", False)):
        search = fit_shared_search(
            X_zas.iloc[proper_index], y_zas.iloc[proper_index], include_stt
        )
        model = search.best_estimator_
        p_calibration = model.predict_proba(X_zas.iloc[calibration_index])[:, 1]
        y_calibration = y_zas.iloc[calibration_index].to_numpy(dtype=int)
        scores = np.where(y_calibration == 1, 1.0 - p_calibration, p_calibration)
        q_hat = conformal_qhat(scores)
        isotonic = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        isotonic.fit(p_calibration, y_calibration)
        for site in ("cleveland", "hungarian", "switzerland", "va"):
            mask = site_hd == site
            y_site = y_hd[mask].to_numpy(dtype=int)
            p_raw = model.predict_proba(X_hd.loc[mask])[:, 1]
            coverage, low, high, set_size = _coverage(y_site, p_raw, q_hat)
            rows.append(
                {
                    "feature_set": feature_label,
                    "site": site,
                    "stage": "before_local_calibration",
                    "n": len(y_site),
                    "n_events": int(y_site.sum()),
                    "coverage": coverage,
                    "coverage_low": low,
                    "coverage_high": high,
                    "mean_set_size": set_size,
                    "q_hat": q_hat,
                    "n_repeats": 1,
                    "reliable": not (
                        len(y_site) < 30 or int(y_site.sum()) < 30 or int((y_site == 0).sum()) < 30
                    ),
                }
            )
            # After local calibration: 200 random 20/80 splits.
            coverages = []
            set_sizes = []
            n_eval = []
            n_events_eval = []
            for _ in range(N_LOCAL_REPEATS):
                positions = np.arange(len(y_site))
                try:
                    cal_pos, eval_pos = train_test_split(
                        positions,
                        test_size=0.8,
                        stratify=y_site,
                        random_state=int(rng.integers(0, 2**31 - 1)),
                    )
                except ValueError:
                    break
                if len(np.unique(y_site[cal_pos])) < 2:
                    continue
                local_iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
                local_iso.fit(p_raw[cal_pos], y_site[cal_pos])
                p_cal = np.clip(local_iso.predict(p_raw[cal_pos]), 0.0, 1.0)
                local_scores = np.where(y_site[cal_pos] == 1, 1.0 - p_cal, p_cal)
                local_q = conformal_qhat(local_scores)
                p_eval = np.clip(local_iso.predict(p_raw[eval_pos]), 0.0, 1.0)
                cov, _, _, size = _coverage(y_site[eval_pos], p_eval, local_q)
                coverages.append(cov)
                set_sizes.append(size)
                n_eval.append(len(eval_pos))
                n_events_eval.append(int(y_site[eval_pos].sum()))
            if coverages:
                rows.append(
                    {
                        "feature_set": feature_label,
                        "site": site,
                        "stage": "after_local_calibration",
                        "n": int(np.mean(n_eval)),
                        "n_events": int(round(np.mean(n_events_eval))),
                        "coverage": float(np.mean(coverages)),
                        "coverage_low": float(np.percentile(coverages, 2.5)),
                        "coverage_high": float(np.percentile(coverages, 97.5)),
                        "mean_set_size": float(np.mean(set_sizes)),
                        "q_hat": float(np.nan),
                        "n_repeats": len(coverages),
                        "reliable": not (
                            len(y_site) < 30
                            or int(y_site.sum()) < 30
                            or int((y_site == 0).sum()) < 30
                        ),
                    }
                )
            else:
                rows.append(
                    {
                        "feature_set": feature_label,
                        "site": site,
                        "stage": "after_local_calibration",
                        "n": 0,
                        "n_events": int(y_site.sum()),
                        "coverage": float("nan"),
                        "coverage_low": float("nan"),
                        "coverage_high": float("nan"),
                        "mean_set_size": float("nan"),
                        "q_hat": float("nan"),
                        "n_repeats": 0,
                        "reliable": False,
                    }
                )
        print(f"[conformal] {feature_label} done", flush=True)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Subgroups
# ---------------------------------------------------------------------------


def subgroup_table(patient: pd.DataFrame, stage5: pd.DataFrame) -> pd.DataFrame:
    repeat0 = stage5[stage5["repeat"] == REPEAT].set_index("row_id")
    rows = []
    for group_type, column in (("sex", "sex"), ("age_band", "age_band")):
        for group in sorted(patient[column].dropna().unique()):
            subset = patient[patient[column] == group]
            y = subset["y"].to_numpy(dtype=int)
            p = subset["p"].to_numpy(dtype=float)
            ids = subset["row_id"].to_numpy()
            n_events = int(y.sum())
            n_normals = int((y == 0).sum())
            reliable = len(subset) >= 30 and n_events >= 30 and n_normals >= 30
            result = compute_metrics(y, p)
            auc = metric_ci(y, p, ids, lambda yy, pp: compute_metrics(yy, pp)["roc_auc"])
            sensitivity = metric_ci(y, p, ids, lambda yy, pp: confusion_rates(yy, pp, 0.5)["sensitivity"])
            specificity = metric_ci(y, p, ids, lambda yy, pp: confusion_rates(yy, pp, 0.5)["specificity"])
            brier = metric_ci(y, p, ids, lambda yy, pp: float(np.mean((pp - yy) ** 2)))
            slope = metric_ci(y, p, ids, lambda yy, pp: calibration_slope_intercept(yy, pp)[0])
            sets = repeat0.loc[subset["row_id"], "prediction_set"].to_numpy()
            covered = np.array(
                [
                    label == "both"
                    or (label == "CAD" and true == 1)
                    or (label == "Normal" and true == 0)
                    for label, true in zip(sets, y)
                ]
            )
            cov_low, cov_high = wilson_interval(int(covered.sum()), len(covered))
            rows.append(
                {
                    "group_type": group_type,
                    "group": group,
                    "n": len(subset),
                    "n_events": n_events,
                    "n_normals": n_normals,
                    "prevalence": float(y.mean()),
                    "roc_auc": auc[0],
                    "auc_low": auc[1],
                    "auc_high": auc[2],
                    "sensitivity": sensitivity[0],
                    "sensitivity_low": sensitivity[1],
                    "sensitivity_high": sensitivity[2],
                    "specificity": specificity[0],
                    "specificity_low": specificity[1],
                    "specificity_high": specificity[2],
                    "false_negative_rate": 1.0 - sensitivity[0] if np.isfinite(sensitivity[0]) else float("nan"),
                    "brier": brier[0],
                    "brier_low": brier[1],
                    "brier_high": brier[2],
                    "calibration_slope": slope[0],
                    "calibration_slope_low": slope[1],
                    "calibration_slope_high": slope[2],
                    "conformal_coverage": float(covered.mean()),
                    "conformal_low": cov_low,
                    "conformal_high": cov_high,
                    "reliable": reliable,
                    "note": "" if reliable else "fewer than 30 patients or fewer than 30 in a class",
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def plot_calibration(reliability: pd.DataFrame, path: Path) -> None:
    variants = [PRIMARY_MODEL, "logreg_raw", "random_forest_raw", "xgboost_raw"]
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 8.0))
    for axis, variant in zip(axes.ravel(), variants):
        subset = reliability[reliability["variant"] == variant]
        axis.plot([0, 1], [0, 1], color="#999999", linewidth=1, linestyle="--")
        axis.errorbar(
            subset["mean_predicted"],
            subset["observed_rate"],
            yerr=[
                subset["observed_rate"] - subset["observed_low"],
                subset["observed_high"] - subset["observed_rate"],
            ],
            fmt="o",
            color="#C0392B" if variant == PRIMARY_MODEL else "#2E86AB",
            markersize=5,
            capsize=3,
        )
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
        axis.set_title(variant.replace("_", " "), fontsize=9.5)
        axis.grid(alpha=0.25)
    axes[0, 0].set_ylabel("Observed CAD rate")
    axes[1, 0].set_ylabel("Observed CAD rate")
    axes[1, 0].set_xlabel("Mean predicted risk")
    axes[1, 1].set_xlabel("Mean predicted risk")
    fig.suptitle(
        "Reliability curves with Wilson intervals (10 quantile bins; 1,515 OOF rows = 5 repeats x 303 patients)",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_confusion(primary: dict, cost: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.0))
    for axis, result, title in (
        (axes[0], primary, "Threshold 0.5"),
        (axes[1], cost, "Cost-optimal threshold"),
    ):
        matrix = np.array([[result["tn"], result["fp"]], [result["fn"], result["tp"]]])
        axis.imshow(matrix, cmap="Blues")
        for row in range(2):
            for column in range(2):
                axis.text(
                    column,
                    row,
                    int(matrix[row, column]),
                    ha="center",
                    va="center",
                    fontsize=13,
                    color="#111111",
                )
        axis.set_xticks([0, 1])
        axis.set_xticklabels(["Normal", "CAD"])
        axis.set_yticks([0, 1])
        axis.set_yticklabels(["Normal", "CAD"])
        axis.set_xlabel("Predicted")
        axis.set_ylabel("Observed")
        axis.set_title(title, fontsize=10)
    fig.suptitle("Confusion matrices on 303 patients (repeat-averaged calibrated risk)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_cost(patient: pd.DataFrame, optimum: float, path: Path) -> None:
    import yaml

    tiers = yaml.safe_load((Path("configs") / "tiers.yaml").read_text(encoding="utf-8"))
    y = patient["y"].to_numpy(dtype=int)
    p = patient["p"].to_numpy(dtype=float)
    thresholds = np.linspace(0.01, 0.99, 99)
    costs = [expected_cost(y, p, threshold) / len(y) for threshold in thresholds]
    fig, axis = plt.subplots(figsize=(8.5, 4.3))
    axis.plot(thresholds, costs, color="#222222", linewidth=1.6)
    axis.axvline(optimum, color="#C0392B", linestyle="--", label=f"cost-optimal {optimum:.3f}")
    axis.axvline(0.5, color="#777777", linestyle=":", label="0.5")
    axis.axvline(float(tiers["low_cutoff"]), color="#2E86AB", linestyle=":", label="Low cutoff")
    axis.axvline(float(tiers["high_cutoff"]), color="#2E86AB", linestyle="-.", label="High cutoff")
    axis.set_xlabel("Threshold")
    axis.set_ylabel("Expected cost per patient\n(missed CAD = 5, false alarm = 1)")
    axis.set_title("Cost-sensitive threshold selection (in-sample curve)", fontsize=10)
    axis.legend(frameon=False, fontsize=8)
    axis.grid(alpha=0.25)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_tiers(tiers: pd.DataFrame, path: Path) -> None:
    subset = tiers[tiers["tier"].isin(["Low", "Moderate", "High"])]
    groups = ["Low", "Moderate", "High"]
    x = np.arange(len(groups))
    width = 0.36
    fig, axis = plt.subplots(figsize=(8.0, 4.3))
    for offset, source, colour in ((-width / 2, "in_sample", "#777777"), (width / 2, "rotating_honest", "#C0392B")):
        part = subset[subset["source"] == source].set_index("tier").loc[groups]
        axis.bar(
            x + offset,
            part["observed_rate"],
            width,
            yerr=[
                part["observed_rate"] - part["ci_low"],
                part["ci_high"] - part["observed_rate"],
            ],
            capsize=3,
            color=colour,
            label=source.replace("_", " "),
        )
    axis.axhline(0.1, color="#999999", linestyle=":", linewidth=1)
    axis.axhline(0.9, color="#999999", linestyle=":", linewidth=1)
    axis.set_xticks(x)
    axis.set_xticklabels(groups)
    axis.set_ylabel("Observed CAD rate (Wilson interval)")
    axis.set_title("Risk tiers: in-sample cutoffs vs rotating held-out application", fontsize=10)
    axis.legend(frameon=False, fontsize=8)
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_intervals(intervals: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))
    groups = ["Low", "Moderate", "High"]
    data = [intervals[intervals["tier"] == group]["interval_width"].to_numpy() for group in groups]
    axes[0].boxplot(data, tick_labels=groups, showfliers=False)
    axes[0].set_ylabel("95% bootstrap risk-interval width")
    axes[0].set_title("Interval width by tier", fontsize=10)
    axes[0].grid(axis="y", alpha=0.25)
    axes[1].scatter(
        intervals["interval_width"],
        intervals["point"],
        c=np.where(intervals["uncertain"], "#C0392B", "#2E86AB"),
        s=12,
        alpha=0.7,
    )
    axes[1].set_xlabel("Interval width")
    axes[1].set_ylabel("Calibrated risk (repeat 0)")
    axes[1].set_title("Red = conformal set uncertain", fontsize=10)
    axes[1].grid(alpha=0.2)
    fig.suptitle("200-bootstrap risk intervals on repeat 0", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_conformal_site(table: pd.DataFrame, path: Path) -> None:
    subset = table[table["feature_set"] == "core5_stt"]
    sites = ["cleveland", "hungarian", "switzerland", "va"]
    fig, axis = plt.subplots(figsize=(8.6, 4.4))
    x = np.arange(len(sites))
    width = 0.36
    for offset, stage, colour in (
        (-width / 2, "before_local_calibration", "#777777"),
        (width / 2, "after_local_calibration", "#2E86AB"),
    ):
        part = subset[subset["stage"] == stage].set_index("site").loc[sites]
        axis.errorbar(
            x + offset,
            part["coverage"],
            yerr=[
                part["coverage"] - part["coverage_low"],
                part["coverage_high"] - part["coverage"],
            ],
            fmt="o",
            capsize=4,
            color=colour,
            label=stage.replace("_", " "),
        )
    axis.axhline(0.9, color="#C0392B", linestyle="--", linewidth=1, label="target 0.90")
    axis.set_xticks(x)
    axis.set_xticklabels([site.capitalize() for site in sites])
    axis.set_ylim(0.0, 1.05)
    axis.set_ylabel("Conformal coverage")
    axis.set_title("Shared-feature LogReg: coverage by site before and after local calibration", fontsize=10)
    axis.legend(frameon=False, fontsize=8)
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_subgroups(table: pd.DataFrame, path: Path) -> None:
    fig, axis = plt.subplots(figsize=(8.6, 4.6))
    order = list(table.index)
    y = np.arange(len(table))
    axis.errorbar(
        table["roc_auc"],
        y,
        xerr=[table["roc_auc"] - table["auc_low"], table["auc_high"] - table["roc_auc"]],
        fmt="o",
        color="#C0392B",
        capsize=3,
        label="AUC",
    )
    axis.errorbar(
        table["conformal_coverage"],
        y + 0.18,
        xerr=[
            table["conformal_coverage"] - table["conformal_low"],
            table["conformal_high"] - table["conformal_coverage"],
        ],
        fmt="s",
        color="#2E86AB",
        capsize=3,
        label="Conformal coverage",
    )
    axis.axvline(0.9, color="#999999", linestyle="--", linewidth=1)
    axis.set_yticks(y)
    axis.set_yticklabels(
        [f"{row.group_type}: {row.group} (n={row.n})" for row in table.itertuples()], fontsize=8
    )
    axis.set_xlim(0.3, 1.02)
    axis.set_xlabel("Estimate with 95% interval")
    axis.set_title("Subgroup performance on ZAS (patient-averaged OOF risk)", fontsize=10)
    axis.legend(frameon=False, fontsize=8, loc="lower left")
    axis.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-figures", action="store_true")
    parser.add_argument("--reuse-intervals", action="store_true")
    args = parser.parse_args()
    ensure_dirs()
    check_data_hashes()
    import time

    started = time.perf_counter()
    X, y, _ = load_zas()
    X_hd, y_hd, site_hd = load_hd()
    stage5, stage2 = load_oof_inputs()

    patient = (
        stage5.groupby("row_id", as_index=False)
        .agg(
            y=("y_true", "first"),
            p=("p_calibrated", "mean"),
            age=("age", "first"),
            sex=("sex", "first"),
            age_band=("age_band", "first"),
        )
    )
    import yaml

    tier_config = yaml.safe_load((Path("configs") / "tiers.yaml").read_text(encoding="utf-8"))
    patient["tier"] = np.where(
        patient["p"] < float(tier_config["low_cutoff"]),
        "Low",
        np.where(
            patient["p"] >= float(tier_config["high_cutoff"]), "High", "Moderate"
        ),
    )
    patient = patient.merge(
        stage5[stage5["repeat"] == REPEAT][["row_id", "uncertain"]], on="row_id", how="left"
    )
    if len(patient) != 303:
        raise RuntimeError("patient table lost rows")

    print("[calibration] building variants")
    variants = calibration_variants(stage5, stage2)
    calibration, reliability = build_calibration_tables(variants)
    write_csv(calibration, REPORTS / "stage6e_calibration.csv")
    write_csv(reliability, REPORTS / "stage6e_reliability.csv")

    print("[confusion] primary model")
    primary_point, primary_rates = bootstrap_confusion(
        patient["y"].to_numpy(dtype=int),
        patient["p"].to_numpy(dtype=float),
        0.5,
        patient["row_id"].to_numpy(),
    )

    print("[cost] threshold selection")
    cost_table_df, cost_stability, cost_honest = cost_table(patient)
    optimum = float(cost_table_df[cost_table_df["threshold_label"] == "cost_optimal"]["threshold"].iloc[0])
    cost_point, cost_rates = bootstrap_confusion(
        patient["y"].to_numpy(dtype=int), patient["p"].to_numpy(dtype=float), optimum, patient["row_id"].to_numpy()
    )
    rates_table = pd.concat(
        [
            primary_rates.assign(setting="threshold_0.5"),
            cost_rates.assign(setting="cost_optimal"),
        ],
        ignore_index=True,
    )
    write_csv(cost_table_df, REPORTS / "stage6e_cost_threshold.csv")
    write_csv(cost_stability, REPORTS / "stage6e_cost_stability.csv")
    write_csv(cost_honest, REPORTS / "stage6e_cost_honest.csv")
    write_csv(rates_table, REPORTS / "stage6e_confusion_rates.csv")

    print("[tiers] rotating honest evaluation")
    tiers, tier_folds = honest_tiers(patient)
    write_csv(tiers, REPORTS / "stage6e_honest_tiers.csv")
    write_csv(tier_folds, REPORTS / "stage6e_tier_folds.csv")

    interval_path = REPORTS / "stage6e_intervals.csv"
    if args.reuse_intervals and interval_path.exists():
        intervals = pd.read_csv(interval_path)
        print("[intervals] reusing saved intervals")
    else:
        print("[intervals] 200 bootstrap refits per repeat-0 fold")
        intervals = build_intervals(X, y, patient)
        write_csv(intervals, interval_path)
    interval_summary = interval_analysis(intervals)
    write_csv(interval_summary, REPORTS / "stage6e_interval_summary.csv")

    print("[conformal] coverage by site")
    conformal = conformal_site_table(X, y, X_hd, y_hd, site_hd)
    write_csv(conformal, REPORTS / "stage6e_conformal_site.csv")

    print("[subgroups] sex and age")
    subgroups = subgroup_table(patient, stage5)
    write_csv(subgroups, REPORTS / "stage6e_subgroups.csv")

    if not args.skip_figures:
        plot_calibration(reliability, FIGURES / "calibration_curves.png")
        plot_confusion(primary_point, cost_point, FIGURES / "confusion_matrix.png")
        plot_cost(patient, optimum, FIGURES / "cost_threshold.png")
        plot_tiers(tiers, FIGURES / "honest_tiers.png")
        plot_intervals(intervals, FIGURES / "risk_intervals.png")
        plot_conformal_site(conformal, FIGURES / "conformal_site.png")
        plot_subgroups(subgroups, FIGURES / "subgroups.png")
        print(f"[saved] figures in {FIGURES.relative_to(REPORTS.parent)}")

    primary_cal = calibration[
        (calibration["variant"] == PRIMARY_MODEL)
        & (calibration["metric"].isin(["calibration_slope", "ece_equal_width", "brier"]))
    ]
    print_table(
        "Calibration of the primary model (95% patient bootstrap CI)",
        primary_cal[["metric", "value", "ci_low", "ci_high", "valid_draws", "boundary_share", "note"]],
    )
    crossfit_cal = calibration[
        (calibration["variant"] == "logreg_crossfit_isotonic")
        & (calibration["metric"].isin(["calibration_slope", "ece_equal_width", "brier"]))
    ]
    print_table(
        "Calibration with 5-fold cross-fitted isotonic on all 303 patients",
        crossfit_cal[["metric", "value", "ci_low", "ci_high", "boundary_share"]],
    )
    print_table("Cost-sensitive thresholds", cost_table_df)
    print_table(
        "Honest rotating tiers (Wilson intervals)",
        tiers[tiers["tier"].isin(["Low", "Moderate", "High", "Low_NPV"])],
    )
    print_table("Risk-interval width", interval_summary)
    print_table(
        "Conformal coverage by site (core5+STT)",
        conformal[conformal["feature_set"] == "core5_stt"],
    )
    print_table("Subgroups", subgroups)

    slope = calibration[
        (calibration["variant"] == PRIMARY_MODEL) & (calibration["metric"] == "calibration_slope")
    ].iloc[0]
    ece_row = calibration[
        (calibration["variant"] == PRIMARY_MODEL) & (calibration["metric"] == "ece_equal_width")
    ].iloc[0]
    crossfit_slope = crossfit_cal[crossfit_cal["metric"] == "calibration_slope"].iloc[0]
    crossfit_ece = crossfit_cal[crossfit_cal["metric"] == "ece_equal_width"].iloc[0]
    low_npv = tiers[(tiers["source"] == "rotating_honest") & (tiers["tier"] == "Low_NPV")].iloc[0]
    width_all = interval_summary[interval_summary["group"] == "All"].iloc[0]
    print_summary(
        [
            f"The deployed fold-local isotonic model has slope {slope['value']:.3f}, Brier {primary_cal[primary_cal['metric']=='brier']['value'].iloc[0]:.3f} and equal-width ECE {ece_row['value']:.3f}; "
            f"{slope['boundary_share']:.1%} of its risks are exactly 0 or 1, so the slope is unstable and far below 1.",
            f"Cross-fitted isotonic on all 303 patients has slope {crossfit_slope['value']:.3f} and equal-width ECE {crossfit_ece['value']:.3f}; pooling calibration rows reduces the 0/1 saturation, but this is a different fitting protocol from the deployed explanations.",
            f"With missed CAD costing 5 times a false alarm, the in-sample optimal threshold is {optimum:.3f}; the rotating honest cost is {cost_honest['expected_cost_per_patient'].iloc[0]:.3f} per patient.",
            f"Rotating tier evaluation keeps Low-tier NPV at {low_npv['observed_rate']:.3f} [{low_npv['ci_low']:.3f}, {low_npv['ci_high']:.3f}], but the cutoffs move between rotations and the Low tier holds only {int(low_npv['n'])} patients.",
            f"Repeat-0 95% risk intervals have mean width {width_all['mean_width']:.3f}; wide intervals and conformal uncertainty overlap only partly (odds ratio {interval_summary['odds_ratio'].iloc[0]:.2f}), and site/subgroup estimates with fewer than 30 patients in either class are flagged unreliable (Switzerland has 8 normal cases).",
        ]
    )
    print(f"Total runtime: {time.perf_counter() - started:.1f}s")


if __name__ == "__main__":
    main()
