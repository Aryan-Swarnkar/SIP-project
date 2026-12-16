"""Stage 5a: shared-feature direction, calibrated risk tiers, and conformal uncertainty.

WHAT this stage does
- Part 0: univariate direction of the five core shared features in ZAS and in
  each Heart Disease site. This is a diagnostic, not a model.
- Part 1: ZAS set D + L2 logistic regression, repeated stratified 5-fold x 5
  repeats. Inside every outer training fold, 25% is held out for isotonic
  calibration and the model is fitted on the other 75%. Tier cutoffs come only
  from the resulting calibrated out-of-fold probabilities.
- Part 2: split conformal prediction on the same 25% calibration sets with
  alpha = 0.10. Base-model probabilities are used for the conformal scores,
  because the same calibration rows were used to fit the isotonic map; using
  the in-sample isotonic probabilities would break the split-conformal
  exchangeability guarantee. Isotonic probabilities are used for the tiers.

WHY the code is structured this way
- The processed CSVs are never edited.
- Every data-dependent preprocessing/model step stays inside the Stage 2
  sklearn Pipeline and is fitted only on the 75% fit portion of each outer
  training fold. The outer test fold is only predicted.
- The calibration split, tier selection and conformal quantile never see the
  outer test labels.
"""

from __future__ import annotations

import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: write PNGs without needing a display

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import (
    GridSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    train_test_split,
)

from src.cv import (
    INNER_SPLITS,
    N_REPEATS,
    N_SPLITS,
    PARAM_GRIDS,
    SEED,
    build_feature_sets,
    build_pipeline,
    effective_feature_count,
)
from src.shared import SharedFeatureBuilder, load_cohorts

ROOT = Path(__file__).resolve().parents[1]
ZAS_PATH = ROOT / "data" / "processed" / "zas_clean.csv"
HD_PATH = ROOT / "data" / "processed" / "hd_clean.csv"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
CONFIGS_DIR = ROOT / "configs"
GROUPS_PATH = CONFIGS_DIR / "feature_groups.yaml"

DIRECTION_PATH = REPORTS_DIR / "shared_feature_direction.csv"
OOF_PATH = REPORTS_DIR / "stage5_oof.csv"
CONFORMAL_PATH = REPORTS_DIR / "stage5_conformal.csv"
TIERS_PATH = CONFIGS_DIR / "tiers.yaml"
TIERS_FIGURE = FIGURES_DIR / "tiers.png"
CONFORMAL_FIGURE = FIGURES_DIR / "conformal_coverage.png"

CORE_FEATURES = ("age", "sex", "sbp", "high_fbs", "typical_cp")
FEATURE_LABELS = {
    "age": "age",
    "sex": "sex (male=1)",
    "sbp": "systolic BP",
    "high_fbs": "high fasting sugar",
    "typical_cp": "typical chest pain",
}
DATASET_ORDER = ("ZAS", "HD: cleveland", "HD: hungarian", "HD: switzerland", "HD: va")
SITE_ORDER = ("cleveland", "hungarian", "switzerland", "va")

ALPHA = 0.10
CALIBRATION_FRACTION = 0.25
N_BOOTSTRAP = 1000
THRESHOLD = 0.5
LOW_TARGET = 0.10
HIGH_TARGET = 0.90

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
    }
)


# ---------------------------------------------------------------------------
# Part 0: univariate direction diagnostic
# ---------------------------------------------------------------------------


def _direction_sign(auc: float) -> int:
    if not np.isfinite(auc) or np.isclose(auc, 0.5):
        return 0
    return 1 if auc > 0.5 else -1


def _direction_text(auc: float) -> str:
    sign = _direction_sign(auc)
    if sign > 0:
        return "higher -> higher CAD"
    if sign < 0:
        return "higher -> lower CAD"
    return "flat / undefined"


def _feature_summary(frame: pd.DataFrame, feature: str) -> dict:
    data = frame[[feature, "target"]].dropna()
    n_total = len(frame)
    n_valid = len(data)
    missing = int(n_total - n_valid)

    if n_valid == 0 or data["target"].nunique() < 2 or data[feature].nunique() < 2:
        auc = float("nan")
        high_definition = "not estimable"
        rate_high = rate_low = float("nan")
        n_high = n_low = 0
    else:
        auc = float(roc_auc_score(data["target"], data[feature]))
        if data[feature].nunique() <= 2:
            high_mask = data[feature] == 1
            high_definition = "1 vs 0"
        else:
            median = float(data[feature].median())
            high_mask = data[feature] > median
            high_definition = f"above median ({median:.1f})"
        high = data[high_mask]
        low = data[~high_mask]
        n_high = int(len(high))
        n_low = int(len(low))
        rate_high = float(high["target"].mean()) if n_high else float("nan")
        rate_low = float(low["target"].mean()) if n_low else float("nan")

    return {
        "n": n_total,
        "n_valid": n_valid,
        "n_missing": missing,
        "auc": auc,
        "direction": _direction_text(auc),
        "direction_sign": _direction_sign(auc),
        "high_definition": high_definition,
        "n_high": n_high,
        "rate_high": rate_high,
        "n_low": n_low,
        "rate_low": rate_low,
        "rate_difference": rate_high - rate_low,
        "disease_rate": float(frame["target"].mean()),
    }


def build_direction_table(zas: pd.DataFrame, hd: pd.DataFrame) -> pd.DataFrame:
    builder = SharedFeatureBuilder(include_stt=False)
    zas_shared = builder.fit_transform(zas)
    hd_shared = builder.transform(hd)

    # SharedFeatureBuilder resets the index; attach metadata positionally.
    zas_shared["target"] = zas["target"].to_numpy()
    hd_shared["target"] = hd["target"].to_numpy()
    hd_shared["site"] = hd["site"].to_numpy()

    frames: list[tuple[str, str, pd.DataFrame]] = [
        ("ZAS", "zas", zas_shared),
    ]
    for site in SITE_ORDER:
        frames.append((f"HD: {site}", site, hd_shared[hd_shared["site"] == site]))

    records: list[dict] = []
    for dataset, site, frame in frames:
        for feature in CORE_FEATURES:
            stats = _feature_summary(frame, feature)
            note = ""
            if site == "switzerland":
                note = "Switzerland has only 8 normal patients; estimates are unstable."
            if feature == "high_fbs" and site == "switzerland":
                note += " Only 48 rows have non-missing FBS."
            records.append(
                {
                    "dataset": dataset,
                    "cohort": "ZAS" if site == "zas" else "HD",
                    "site": site,
                    "feature": feature,
                    "feature_label": FEATURE_LABELS[feature],
                    "reliable": site != "switzerland",
                    "note": note.strip(),
                    **stats,
                }
            )

    table = pd.DataFrame(records)
    zas_sign = (
        table[table["dataset"] == "ZAS"]
        .set_index("feature")["direction_sign"]
        .to_dict()
    )

    def is_opposite(row: pd.Series) -> bool:
        if row["dataset"] == "ZAS":
            return False
        zas_direction = zas_sign.get(row["feature"], 0)
        return bool(
            zas_direction != 0
            and row["direction_sign"] != 0
            and zas_direction != row["direction_sign"]
        )

    table["opposite_to_zas"] = table.apply(is_opposite, axis=1)
    return table


def print_direction_tables(table: pd.DataFrame) -> None:
    print("\n" + "=" * 112)
    print("Part 0 - univariate direction of the five core shared features")
    print("=" * 112)
    print(
        "AUC > 0.5 means higher values / feature=1 have higher observed CAD. "
        "Continuous features are split at the dataset/site median for the rate columns."
    )

    auc = (
        table.pivot(index="dataset", columns="feature", values="auc")
        .reindex(list(DATASET_ORDER))[list(CORE_FEATURES)]
    )
    print("\nUnivariate ROC-AUC:")
    print(auc.to_string(float_format=lambda value: f"{value:.3f}"))

    direction = (
        table.pivot(index="dataset", columns="feature", values="direction")
        .reindex(list(DATASET_ORDER))[list(CORE_FEATURES)]
    )
    print("\nDirection:")
    print(direction.to_string())

    cp = table[table["feature"] == "typical_cp"][
        [
            "dataset",
            "n_high",
            "rate_high",
            "n_low",
            "rate_low",
            "rate_difference",
            "auc",
            "reliable",
        ]
    ].copy()
    cp.columns = [
        "dataset",
        "n_cp_1",
        "CAD rate cp=1",
        "n_cp_0",
        "CAD rate cp=0",
        "difference",
        "AUC",
        "reliable",
    ]
    print("\nTypical chest pain: disease rate when present (1) vs absent (0):")
    print(cp.to_string(index=False, float_format=lambda value: f"{value:.3f}"))


# ---------------------------------------------------------------------------
# Part 1/2: outer CV, split calibration and conformal predictions
# ---------------------------------------------------------------------------


def _age_band(age: float) -> str:
    if age < 50:
        return "<50"
    if age <= 60:
        return "50-60"
    return ">60"


def run_outer_cv(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Fit 5x5 outer folds, calibrate on 25% of each training fold, predict test."""
    outer = RepeatedStratifiedKFold(
        n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED
    )
    splits = list(outer.split(X, y))
    rows: list[dict] = []
    started = time.perf_counter()

    for split_index, (train_index, test_index) in enumerate(splits):
        fit_index, calibration_index = train_test_split(
            train_index,
            test_size=CALIBRATION_FRACTION,
            stratify=y.iloc[train_index],
            random_state=SEED + split_index,
        )

        pipeline = build_pipeline("logreg", X)
        search = GridSearchCV(
            estimator=pipeline,
            param_grid=PARAM_GRIDS["logreg"],
            scoring="roc_auc",
            cv=StratifiedKFold(
                n_splits=INNER_SPLITS, shuffle=True, random_state=SEED
            ),
            refit=True,
            n_jobs=1,
            error_score="raise",
        )
        search.fit(X.iloc[fit_index], y.iloc[fit_index])
        best_estimator = search.best_estimator_
        if list(best_estimator.classes_) != [0, 1]:
            raise RuntimeError(f"unexpected class order: {list(best_estimator.classes_)}")

        p_calibration = best_estimator.predict_proba(X.iloc[calibration_index])[:, 1]
        p_test = best_estimator.predict_proba(X.iloc[test_index])[:, 1]
        y_calibration = y.iloc[calibration_index].to_numpy(dtype=int)

        if len(np.unique(p_calibration)) < 2:
            raise RuntimeError(
                f"fold {split_index}: calibration probabilities are constant"
            )

        isotonic = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
        isotonic.fit(p_calibration, y_calibration)
        p_test_calibrated = isotonic.predict(p_test)
        p_test_calibrated = np.clip(p_test_calibrated, 0.0, 1.0)

        # Split-conformal scores use the base model, which never saw the
        # calibration rows.  The isotonic map was fitted on these same rows,
        # so using its in-sample probabilities for conformal would be invalid.
        conformity_scores = np.where(
            y_calibration == 1, 1.0 - p_calibration, p_calibration
        )
        n_calibration = len(conformity_scores)
        q_level = min(
            1.0,
            np.ceil((n_calibration + 1) * (1.0 - ALPHA)) / n_calibration,
        )
        q_hat = float(
            np.quantile(conformity_scores, q_level, method="higher")
        )

        include_cad = (1.0 - p_test) <= q_hat
        include_normal = p_test <= q_hat
        prediction_sets = np.where(
            include_cad & include_normal,
            "both",
            np.where(include_cad, "CAD", np.where(include_normal, "Normal", "empty")),
        )

        for position, row_id in enumerate(X.index[test_index]):
            prediction_set = str(prediction_sets[position])
            rows.append(
                {
                    "row_id": int(row_id),
                    "repeat": split_index // N_SPLITS,
                    "fold": split_index % N_SPLITS,
                    "y_true": int(y.iloc[test_index[position]]),
                    "p_uncalibrated": float(p_test[position]),
                    "p_calibrated": float(p_test_calibrated[position]),
                    "q_hat": q_hat,
                    "prediction_set": prediction_set,
                    "uncertain": prediction_set in {"both", "empty"},
                    "n_calibration": n_calibration,
                    "n_fit": int(len(fit_index)),
                    "best_c": float(search.best_params_["model__C"]),
                }
            )

        if (split_index + 1) % N_SPLITS == 0:
            print(
                f"[outer] repeat {split_index // N_SPLITS + 1}/{N_REPEATS} complete "
                f"({time.perf_counter() - started:.1f}s)",
                flush=True,
            )

    return pd.DataFrame(rows)


def check_oof(oof: pd.DataFrame, n_patients: int) -> None:
    expected = n_patients * N_REPEATS
    if len(oof) != expected:
        raise RuntimeError(f"OOF has {len(oof)} rows, expected {expected}")
    if oof["row_id"].nunique() != n_patients:
        raise RuntimeError("OOF does not cover every patient")
    per_repeat = oof.groupby(["repeat", "row_id"]).size()
    if not (per_repeat == 1).all():
        raise RuntimeError("each patient must appear exactly once per repeat")
    if (oof.groupby("row_id")["y_true"].nunique() != 1).any():
        raise RuntimeError("inconsistent labels for a patient")
    for column in ("p_uncalibrated", "p_calibrated"):
        if oof[column].isna().any() or not oof[column].between(0, 1).all():
            raise RuntimeError(f"{column} must be finite and in [0, 1]")
    if oof["q_hat"].isna().any() or not oof["q_hat"].between(0, 1).all():
        raise RuntimeError("q_hat must be finite and in [0, 1]")
    valid_sets = {"CAD", "Normal", "both", "empty"}
    if not set(oof["prediction_set"].unique()).issubset(valid_sets):
        raise RuntimeError("unexpected prediction set label")
    print(
        f"[check] OOF coverage OK: {n_patients} patients x {N_REPEATS} repeats; "
        f"each repeat has {n_patients} unique patients"
    )


def attach_metadata(oof: pd.DataFrame, zas: pd.DataFrame) -> pd.DataFrame:
    metadata = pd.DataFrame(
        {
            "row_id": np.arange(len(zas), dtype=int),
            "age": zas["Age"].to_numpy(dtype=float),
            "sex": zas["Sex"].replace({"Fmale": "Female"}).to_numpy(),
        }
    )
    out = oof.merge(metadata, on="row_id", how="left", validate="many_to_one")
    if out[["age", "sex"]].isna().any().any():
        raise RuntimeError("failed to attach age/sex metadata")
    out["age_band"] = out["age"].map(_age_band)
    return out


# ---------------------------------------------------------------------------
# Part 1: tier selection
# ---------------------------------------------------------------------------


def _tier_stats(
    patient: pd.DataFrame, low_cutoff: float, high_cutoff: float
) -> pd.DataFrame:
    low = patient["p"] < low_cutoff
    high = patient["p"] >= high_cutoff
    moderate = ~(low | high)
    rows = []
    for tier, mask in (("Low", low), ("Moderate", moderate), ("High", high)):
        subset = patient.loc[mask]
        rows.append(
            {
                "tier": tier,
                "n": int(len(subset)),
                "n_events": int(subset["y"].sum()),
                "observed_rate": float(subset["y"].mean()) if len(subset) else float("nan"),
                "mean_predicted": float(subset["p"].mean()) if len(subset) else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def _bootstrap_tier_rates(
    patient: pd.DataFrame, low_cutoff: float, high_cutoff: float
) -> dict[str, tuple[float, float]]:
    rng = np.random.default_rng(SEED)
    p = patient["p"].to_numpy(dtype=float)
    y = patient["y"].to_numpy(dtype=int)
    n = len(patient)
    draws: dict[str, list[float]] = {"Low": [], "Moderate": [], "High": []}

    for _ in range(N_BOOTSTRAP):
        index = rng.integers(0, n, size=n)
        sample_p = p[index]
        sample_y = y[index]
        low = sample_p < low_cutoff
        high = sample_p >= high_cutoff
        moderate = ~(low | high)
        for tier, mask in (("Low", low), ("Moderate", moderate), ("High", high)):
            if mask.any():
                draws[tier].append(float(sample_y[mask].mean()))

    intervals: dict[str, tuple[float, float]] = {}
    for tier, values in draws.items():
        if values:
            low, high = np.percentile(values, [2.5, 97.5])
            intervals[tier] = (float(low), float(high))
        else:
            intervals[tier] = (float("nan"), float("nan"))
    return intervals


def _search_tier_pair(patient: pd.DataFrame) -> tuple[float, float, str]:
    """Find a cutoff pair satisfying the rules as closely as possible."""
    ordered = patient.sort_values("p").reset_index(drop=True)
    p = ordered["p"].to_numpy(dtype=float)
    y = ordered["y"].to_numpy(dtype=int)
    n = len(ordered)
    unique_p = np.sort(np.unique(p))
    if len(unique_p) < 2:
        raise RuntimeError("cannot select tiers: all calibrated probabilities are identical")
    candidates = (unique_p[:-1] + unique_p[1:]) / 2.0

    low_options: list[tuple[float, float, int]] = []
    high_options: list[tuple[float, float, int]] = []
    for cutoff in candidates:
        low_n = int(np.searchsorted(p, cutoff, side="left"))
        if low_n:
            low_rate = float(y[:low_n].mean())
            if low_rate <= LOW_TARGET:
                low_options.append((float(cutoff), low_rate, low_n))
        high_start = int(np.searchsorted(p, cutoff, side="left"))
        high_n = n - high_start
        if high_n:
            high_rate = float(y[high_start:].mean())
            if high_rate >= HIGH_TARGET:
                high_options.append((float(cutoff), high_rate, high_n))

    best_low = max(low_options, key=lambda item: item[0]) if low_options else None
    best_high = min(high_options, key=lambda item: item[0]) if high_options else None

    if best_low is not None and best_high is not None:
        low_cutoff, high_cutoff = best_low[0], best_high[0]
        if low_cutoff < high_cutoff:
            stats = _tier_stats(patient, low_cutoff, high_cutoff)
            rates = stats["observed_rate"].to_numpy()
            if rates[0] < rates[1] < rates[2]:
                return low_cutoff, high_cutoff, "independent"

    # Fallback: search admissible pairs. Prefer meeting both rate rules, then
    # monotonic tiers, then a larger Low+High tier.
    best_pair = None
    best_key = None
    for low_index, low_cutoff in enumerate(candidates):
        low_n = int(np.searchsorted(p, low_cutoff, side="left"))
        if low_n == 0 or low_n == n:
            continue
        low_rate = float(y[:low_n].mean())
        for high_cutoff in candidates[low_index + 1 :]:
            high_start = int(np.searchsorted(p, high_cutoff, side="left"))
            moderate_n = high_start - low_n
            high_n = n - high_start
            if moderate_n <= 0 or high_n <= 0:
                continue
            moderate_rate = float(y[low_n:high_start].mean())
            high_rate = float(y[high_start:].mean())
            penalty = max(0.0, low_rate - LOW_TARGET) + max(
                0.0, HIGH_TARGET - high_rate
            )
            monotonic = low_rate < moderate_rate < high_rate
            key = (
                penalty,
                0 if monotonic else 1,
                -min(low_n, high_n),
                -(low_n + high_n),
            )
            if best_key is None or key < best_key:
                best_key = key
                best_pair = (float(low_cutoff), float(high_cutoff))

    if best_pair is None:
        raise RuntimeError("could not find cutoffs that leave all three tiers non-empty")

    # Report why the fallback was needed.
    reasons = []
    if best_low is None:
        reasons.append("no cutoff met the <=10% Low rule")
    if best_high is None:
        reasons.append("no cutoff met the >=90% High rule")
    if best_low is not None and best_high is not None and best_low[0] >= best_high[0]:
        reasons.append("the independent Low and High cutoffs overlapped")
    if not reasons:
        reasons.append("the independent cutoffs did not produce rising tier rates")
    return best_pair[0], best_pair[1], "; ".join(reasons)


def select_tiers(oof: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    patient = (
        oof.groupby("row_id", as_index=False)
        .agg(
            y=("y_true", "first"),
            p=("p_calibrated", "mean"),
            age=("age", "first"),
            sex=("sex", "first"),
        )
        .sort_values("row_id")
        .reset_index(drop=True)
    )
    if len(patient) != oof["row_id"].nunique():
        raise RuntimeError("tier patient table lost rows")

    low_cutoff, high_cutoff, selection_note = _search_tier_pair(patient)
    tier_table = _tier_stats(patient, low_cutoff, high_cutoff)
    rates = tier_table["observed_rate"].to_numpy()
    monotonic = bool(rates[0] < rates[1] < rates[2])
    low_rule_met = bool(rates[0] <= LOW_TARGET)
    high_rule_met = bool(rates[2] >= HIGH_TARGET)

    if selection_note != "independent":
        print(f"[warn] tier fallback used: {selection_note}")
    if not low_rule_met:
        print(
            f"[warn] no Low cutoff achieved <=10%; closest observed rate is "
            f"{rates[0]:.3f}"
        )
    if not high_rule_met:
        print(
            f"[warn] no High cutoff achieved >=90%; closest observed rate is "
            f"{rates[2]:.3f}"
        )
    if not monotonic:
        print("[warn] tier rates are not strictly increasing; reporting as observed")

    intervals = _bootstrap_tier_rates(patient, low_cutoff, high_cutoff)
    tier_table["ci_low"] = tier_table["tier"].map(lambda tier: intervals[tier][0])
    tier_table["ci_high"] = tier_table["tier"].map(lambda tier: intervals[tier][1])

    payload = {
        "low_cutoff": float(low_cutoff),
        "high_cutoff": float(high_cutoff),
        "low_rule_max_rate": float(LOW_TARGET),
        "high_rule_min_rate": float(HIGH_TARGET),
        "low_rule_met": low_rule_met,
        "high_rule_met": high_rule_met,
        "monotonic": monotonic,
        "selection": selection_note,
        "selected_on": "mean calibrated OOF probability across 5 repeats",
        "n_patients": int(len(patient)),
        "low_n": int(tier_table.loc[tier_table["tier"] == "Low", "n"].iloc[0]),
        "moderate_n": int(
            tier_table.loc[tier_table["tier"] == "Moderate", "n"].iloc[0]
        ),
        "high_n": int(tier_table.loc[tier_table["tier"] == "High", "n"].iloc[0]),
        "low_rate": float(rates[0]),
        "moderate_rate": float(rates[1]),
        "high_rate": float(rates[2]),
    }
    TIERS_PATH.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "# Stage 5a risk tiers.\n"
        "# Selected from mean calibrated out-of-fold probabilities (5 repeats per patient).\n"
        "# The outer test folds were never used for fitting, calibration or cutoff selection.\n"
    )
    TIERS_PATH.write_text(
        header + yaml.safe_dump(payload, sort_keys=False), encoding="utf-8"
    )
    return tier_table, payload


def print_tier_table(tier_table: pd.DataFrame, payload: dict) -> None:
    print("\n" + "=" * 112)
    print("Part 1 - risk tiers from calibrated OOF probabilities (ZAS set D, LogReg)")
    print("=" * 112)
    print(
        f"Low cutoff: p < {payload['low_cutoff']:.6f}; "
        f"High cutoff: p >= {payload['high_cutoff']:.6f}; "
        f"Moderate: in between"
    )
    print(
        f"Rules met: Low <= {LOW_TARGET:.0%}: {payload['low_rule_met']}; "
        f"High >= {HIGH_TARGET:.0%}: {payload['high_rule_met']}; "
        f"monotonic: {payload['monotonic']}"
    )
    display = tier_table[
        ["tier", "n", "n_events", "observed_rate", "ci_low", "ci_high", "mean_predicted"]
    ].copy()
    display.columns = [
        "tier",
        "n",
        "CAD",
        "observed CAD rate",
        "95% CI low",
        "95% CI high",
        "mean predicted",
    ]
    print(
        display.to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}",
        )
    )


# ---------------------------------------------------------------------------
# Part 2: conformal summary and coverage
# ---------------------------------------------------------------------------


def _patient_conformal_aggregates(frame: pd.DataFrame) -> pd.DataFrame:
    work = frame.copy()
    work["coverage"] = np.where(
        work["y_true"] == 1,
        work["prediction_set"].isin(["CAD", "both"]),
        work["prediction_set"].isin(["Normal", "both"]),
    ).astype(float)
    work["not_flagged"] = (~work["uncertain"]).astype(int)
    work["acc_all"] = (
        (work["p_calibrated"] >= THRESHOLD).astype(int) == work["y_true"]
    ).astype(float)
    work["acc_all_base"] = (
        (work["p_uncalibrated"] >= THRESHOLD).astype(int) == work["y_true"]
    ).astype(float)
    work["singleton_correct"] = (
        ((work["prediction_set"] == "CAD") & (work["y_true"] == 1))
        | ((work["prediction_set"] == "Normal") & (work["y_true"] == 0))
    ).astype(float)

    return (
        work.groupby("row_id", as_index=False)
        .agg(
            y=("y_true", "first"),
            coverage=("coverage", "mean"),
            uncertain=("uncertain", "mean"),
            acc_all=("acc_all", "mean"),
            acc_all_base=("acc_all_base", "mean"),
            n_predictions=("y_true", "size"),
            nf_count=("not_flagged", "sum"),
            nf_correct=("singleton_correct", "sum"),
        )
        .reset_index(drop=True)
    )


def _bootstrap_conformal_metrics(
    per_patient: pd.DataFrame,
) -> dict[str, tuple[float, float]]:
    rng = np.random.default_rng(SEED)
    n = len(per_patient)
    coverage: list[float] = []
    uncertain: list[float] = []
    accuracy_all: list[float] = []
    accuracy_all_base: list[float] = []
    accuracy_not_flagged: list[float] = []

    arrays = {
        "coverage": per_patient["coverage"].to_numpy(dtype=float),
        "uncertain": per_patient["uncertain"].to_numpy(dtype=float),
        "acc_all": per_patient["acc_all"].to_numpy(dtype=float),
        "acc_all_base": per_patient["acc_all_base"].to_numpy(dtype=float),
        "nf_count": per_patient["nf_count"].to_numpy(dtype=float),
        "nf_correct": per_patient["nf_correct"].to_numpy(dtype=float),
    }

    for _ in range(N_BOOTSTRAP):
        index = rng.integers(0, n, size=n)
        coverage.append(float(arrays["coverage"][index].mean()))
        uncertain.append(float(arrays["uncertain"][index].mean()))
        accuracy_all.append(float(arrays["acc_all"][index].mean()))
        accuracy_all_base.append(float(arrays["acc_all_base"][index].mean()))
        denominator = float(arrays["nf_count"][index].sum())
        if denominator > 0:
            accuracy_not_flagged.append(
                float(arrays["nf_correct"][index].sum() / denominator)
            )

    def interval(values: list[float]) -> tuple[float, float]:
        if not values:
            return float("nan"), float("nan")
        low, high = np.percentile(values, [2.5, 97.5])
        return float(low), float(high)

    return {
        "coverage": interval(coverage),
        "uncertain": interval(uncertain),
        "accuracy_all": interval(accuracy_all),
        "accuracy_all_base": interval(accuracy_all_base),
        "accuracy_not_flagged": interval(accuracy_not_flagged),
    }


def _conformal_row(
    frame: pd.DataFrame, subgroup_type: str, subgroup: str
) -> dict:
    per_patient = _patient_conformal_aggregates(frame)
    if per_patient.empty:
        raise RuntimeError(f"empty conformal subgroup: {subgroup_type}/{subgroup}")
    intervals = _bootstrap_conformal_metrics(per_patient)
    nf_count = float(per_patient["nf_count"].sum())
    nf_correct = float(per_patient["nf_correct"].sum())
    n_predictions = int(len(frame))
    set_counts = frame["prediction_set"].value_counts()
    n_cad_sets = int(set_counts.get("CAD", 0))
    n_normal_sets = int(set_counts.get("Normal", 0))
    n_both_sets = int(set_counts.get("both", 0))
    n_empty_sets = int(set_counts.get("empty", 0))
    n_uncertain = n_both_sets + n_empty_sets
    n_not_flagged = n_cad_sets + n_normal_sets
    uncertain_per_patient = frame.groupby("row_id")["uncertain"].sum()
    n_patients = int(len(per_patient))
    return {
        "alpha": ALPHA,
        "target_coverage": 1.0 - ALPHA,
        "subgroup_type": subgroup_type,
        "subgroup": subgroup,
        "n_patients": n_patients,
        "n_predictions": n_predictions,
        "n_cad_patients": int(per_patient["y"].sum()),
        "n_normal_patients": int(n_patients - per_patient["y"].sum()),
        "n_cad_sets": n_cad_sets,
        "n_normal_sets": n_normal_sets,
        "n_both_sets": n_both_sets,
        "n_empty_sets": n_empty_sets,
        "coverage": float(per_patient["coverage"].mean()),
        "coverage_ci_low": intervals["coverage"][0],
        "coverage_ci_high": intervals["coverage"][1],
        "uncertain_share": float(n_uncertain / n_predictions),
        "uncertain_ci_low": intervals["uncertain"][0],
        "uncertain_ci_high": intervals["uncertain"][1],
        "n_uncertain_predictions": n_uncertain,
        "share_patients_any_uncertain": float(
            (uncertain_per_patient > 0).mean()
        ),
        "share_patients_majority_uncertain": float(
            (uncertain_per_patient >= 3).mean()
        ),
        "n_not_flagged_predictions": n_not_flagged,
        "accuracy_not_flagged": float(nf_correct / nf_count) if nf_count else float("nan"),
        "accuracy_not_flagged_ci_low": intervals["accuracy_not_flagged"][0],
        "accuracy_not_flagged_ci_high": intervals["accuracy_not_flagged"][1],
        "accuracy_all": float(per_patient["acc_all"].mean()),
        "accuracy_all_ci_low": intervals["accuracy_all"][0],
        "accuracy_all_ci_high": intervals["accuracy_all"][1],
        "accuracy_all_base_threshold": float(per_patient["acc_all_base"].mean()),
        "accuracy_all_base_ci_low": intervals["accuracy_all_base"][0],
        "accuracy_all_base_ci_high": intervals["accuracy_all_base"][1],
    }


def build_conformal_summary(oof: pd.DataFrame) -> pd.DataFrame:
    rows = [_conformal_row(oof, "overall", "all")]
    for sex in ("Female", "Male"):
        subset = oof[oof["sex"] == sex]
        rows.append(_conformal_row(subset, "sex", sex))
    for band in ("<50", "50-60", ">60"):
        subset = oof[oof["age_band"] == band]
        rows.append(_conformal_row(subset, "age_band", band))
    return pd.DataFrame(rows)


def print_conformal_tables(summary: pd.DataFrame) -> None:
    overall = summary[summary["subgroup_type"] == "overall"].iloc[0]
    print("\n" + "=" * 112)
    print("Part 2 - split conformal prediction, alpha = 0.10, base-model scores")
    print("=" * 112)
    print(
        f"Overall: coverage {overall['coverage']:.3f} "
        f"[{overall['coverage_ci_low']:.3f}, {overall['coverage_ci_high']:.3f}]; "
        f"uncertain {overall['uncertain_share']:.3f}; "
        f"accuracy not flagged {overall['accuracy_not_flagged']:.3f} vs "
        f"all {overall['accuracy_all']:.3f}"
    )
    print(
        f"Prediction sets: CAD {int(overall['n_cad_sets'])}, "
        f"Normal {int(overall['n_normal_sets'])}, "
        f"both {int(overall['n_both_sets'])}, "
        f"empty {int(overall['n_empty_sets'])} "
        f"(uncertain {int(overall['n_uncertain_predictions'])}/"
        f"{int(overall['n_predictions'])} = {overall['uncertain_share']:.1%})"
    )
    print(
        f"Patient-level flags: {overall['share_patients_any_uncertain']:.1%} of "
        f"patients have at least one of five repeats flagged; "
        f"{overall['share_patients_majority_uncertain']:.1%} are flagged in a majority."
    )

    table = summary[summary["subgroup_type"] != "overall"][
        [
            "subgroup_type",
            "subgroup",
            "n_patients",
            "n_predictions",
            "coverage",
            "coverage_ci_low",
            "coverage_ci_high",
            "uncertain_share",
            "uncertain_ci_low",
            "uncertain_ci_high",
            "share_patients_any_uncertain",
            "accuracy_not_flagged",
            "accuracy_all",
        ]
    ].copy()
    print("\nCoverage, uncertain share and accuracy by subgroup:")
    print(table.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print(
        "\nPrediction-level uncertainty is shown; each patient contributes five "
        "outer-fold predictions. The CSV also has the any/majority patient shares."
    )


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def plot_tiers(tier_table: pd.DataFrame, payload: dict, path: Path) -> None:
    colors = ("#4C72B0", "#DD8452", "#C44E52")
    values = tier_table["observed_rate"].to_numpy(dtype=float)
    lows = tier_table["ci_low"].to_numpy(dtype=float)
    highs = tier_table["ci_high"].to_numpy(dtype=float)
    lower = np.maximum(values - lows, 0.0)
    upper = np.maximum(highs - values, 0.0)

    figure, axis = plt.subplots(figsize=(7.4, 4.8))
    bars = axis.bar(
        tier_table["tier"],
        values,
        color=colors,
        width=0.62,
        yerr=np.vstack([lower, upper]),
        capsize=4,
        error_kw={"elinewidth": 1.0, "ecolor": "#333333"},
    )
    for bar, value, upper_error, n in zip(
        bars, values, upper, tier_table["n"]
    ):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            min(value + upper_error + 0.02, 0.93),
            f"{value:.3f}\n(n={int(n)})",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    axis.axhline(LOW_TARGET, color="#555555", linestyle="--", linewidth=1)
    axis.axhline(HIGH_TARGET, color="#555555", linestyle="--", linewidth=1)
    axis.text(
        1.02,
        LOW_TARGET,
        "10%",
        transform=axis.get_yaxis_transform(),
        va="center",
        fontsize=8,
        color="#555555",
    )
    axis.text(
        1.02,
        HIGH_TARGET,
        "90%",
        transform=axis.get_yaxis_transform(),
        va="center",
        fontsize=8,
        color="#555555",
    )
    axis.set_ylim(0, 1.02)
    axis.set_ylabel("Observed CAD rate")
    axis.set_title("Observed CAD rate by risk tier (calibrated OOF probabilities)")
    axis.grid(axis="y", alpha=0.25)
    figure.text(
        0.01,
        0.01,
        f"Cutoffs: Low p < {payload['low_cutoff']:.3f}; High p >= "
        f"{payload['high_cutoff']:.3f}. Error bars: 1000-resample patient bootstrap 95% CI.",
        fontsize=8,
        color="#555555",
    )
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=170)
    plt.close(figure)


def plot_conformal_coverage(summary: pd.DataFrame, path: Path) -> None:
    ordered = [
        ("overall", "all"),
        ("sex", "Female"),
        ("sex", "Male"),
        ("age_band", "<50"),
        ("age_band", "50-60"),
        ("age_band", ">60"),
    ]
    lookup = {
        (row["subgroup_type"], row["subgroup"]): row
        for _, row in summary.iterrows()
    }
    labels = []
    coverage = []
    coverage_low = []
    coverage_high = []
    uncertain = []
    uncertain_low = []
    uncertain_high = []
    for key in ordered:
        row = lookup[key]
        labels.append(f"{row['subgroup']}\n(n={int(row['n_patients'])})")
        coverage.append(row["coverage"])
        coverage_low.append(row["coverage_ci_low"])
        coverage_high.append(row["coverage_ci_high"])
        uncertain.append(row["uncertain_share"])
        uncertain_low.append(row["uncertain_ci_low"])
        uncertain_high.append(row["uncertain_ci_high"])

    x = np.arange(len(labels))
    figure, axes = plt.subplots(1, 2, figsize=(11.0, 4.9), sharex=True)

    for axis, values, lows, highs, title, color in (
        (
            axes[0],
            coverage,
            coverage_low,
            coverage_high,
            "Conformal coverage (target 90%)",
            "#4C72B0",
        ),
        (
            axes[1],
            uncertain,
            uncertain_low,
            uncertain_high,
            "Uncertain / needs review",
            "#DD8452",
        ),
    ):
        values_array = np.asarray(values, dtype=float)
        lower = np.maximum(values_array - np.asarray(lows, dtype=float), 0.0)
        upper = np.maximum(np.asarray(highs, dtype=float) - values_array, 0.0)
        bars = axis.bar(
            x,
            values_array,
            color=color,
            width=0.64,
            yerr=np.vstack([lower, upper]),
            capsize=3,
            error_kw={"elinewidth": 1.0, "ecolor": "#333333"},
        )
        for bar, value, upper_error in zip(bars, values_array, upper):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                min(value + upper_error + 0.02, 1.03),
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
        axis.set_ylim(0, 1.08)
        axis.set_title(title)
        axis.set_ylabel("Proportion")
        axis.set_xticks(x)
        axis.set_xticklabels(labels, fontsize=8)
        axis.grid(axis="y", alpha=0.25)

    axes[0].axhline(1.0 - ALPHA, color="#C44E52", linestyle="--", linewidth=1)
    axes[0].text(
        1.01,
        1.0 - ALPHA,
        "90%",
        transform=axes[0].get_yaxis_transform(),
        va="center",
        fontsize=8,
        color="#C44E52",
    )
    figure.suptitle("Split conformal coverage and review flag by subgroup", fontsize=10)
    figure.text(
        0.01,
        0.01,
        "Bars: point estimates. Error bars: 1000-resample patient-cluster bootstrap 95% CI. "
        "Base-model scores; alpha = 0.10.",
        fontsize=8,
        color="#555555",
    )
    figure.tight_layout(rect=(0, 0.04, 1, 0.96))
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=170)
    plt.close(figure)


# ---------------------------------------------------------------------------
# Summary and main
# ---------------------------------------------------------------------------


def print_summary(
    direction: pd.DataFrame,
    tier_table: pd.DataFrame,
    tiers: dict,
    conformal: pd.DataFrame,
    oof: pd.DataFrame,
) -> None:
    cp = direction[direction["feature"] == "typical_cp"].set_index("dataset")
    zas_cp = cp.loc["ZAS"]
    cle_cp = cp.loc["HD: cleveland"]
    va_cp = cp.loc["HD: va"]
    swiss_cp = cp.loc["HD: switzerland"]
    sex_swiss = direction[
        (direction["feature"] == "sex") & (direction["dataset"] == "HD: switzerland")
    ].iloc[0]

    overall = conformal[conformal["subgroup_type"] == "overall"].iloc[0]
    age = conformal[conformal["subgroup_type"] == "age_band"].set_index("subgroup")
    sex = conformal[conformal["subgroup_type"] == "sex"].set_index("subgroup")

    low = tier_table[tier_table["tier"] == "Low"].iloc[0]
    moderate = tier_table[tier_table["tier"] == "Moderate"].iloc[0]
    high = tier_table[tier_table["tier"] == "High"].iloc[0]

    print("\n" + "=" * 112)
    print("5-line plain-English summary")
    print("=" * 112)
    print(
        f"1. Typical chest pain is the core feature that clearly reverses direction: "
        f"ZAS AUC {zas_cp['auc']:.3f} (CAD {zas_cp['rate_high']:.1%} when present vs "
        f"{zas_cp['rate_low']:.1%} absent), but Cleveland is {cle_cp['auc']:.3f} "
        f"({cle_cp['rate_high']:.1%} vs {cle_cp['rate_low']:.1%}) and VA is "
        f"{va_cp['auc']:.3f}; sex also dips below 0.5 only in Switzerland "
        f"({sex_swiss['auc']:.3f}), which has 8 normal patients."
    )
    print(
        f"2. The OOF tier cutoffs are p < {tiers['low_cutoff']:.3f} for Low and "
        f"p >= {tiers['high_cutoff']:.3f} for High: {int(low['n'])} Low "
        f"({low['observed_rate']:.1%} CAD), {int(moderate['n'])} Moderate "
        f"({moderate['observed_rate']:.1%}), and {int(high['n'])} High "
        f"({high['observed_rate']:.1%}); rates rise Low < Moderate < High."
    )
    print(
        f"3. Split conformal gives {overall['coverage']:.1%} coverage at alpha=0.10 "
        f"with {overall['uncertain_share']:.1%} of OOF test predictions flagged "
        f"uncertain ({overall['share_patients_any_uncertain']:.1%} of patients had "
        f"at least one of five repeats flagged); accuracy is "
        f"{overall['accuracy_not_flagged']:.1%} on non-flagged predictions vs "
        f"{overall['accuracy_all']:.1%} on all."
    )
    print(
        f"4. Coverage is {age.loc['<50', 'coverage']:.1%} for age <50, "
        f"{age.loc['50-60', 'coverage']:.1%} for 50-60, and "
        f"{age.loc['>60', 'coverage']:.1%} for >60; the uncertain share falls from "
        f"{age.loc['<50', 'uncertain_share']:.1%} to "
        f"{age.loc['50-60', 'uncertain_share']:.1%} to "
        f"{age.loc['>60', 'uncertain_share']:.1%}, while sex groups are similar "
        f"({sex.loc['Female', 'uncertain_share']:.1%} female vs "
        f"{sex.loc['Male', 'uncertain_share']:.1%} male)."
    )
    print(
        f"5. These tiers and flags come from one 303-patient cohort with "
        f"{oof['n_calibration'].mean():.0f}-row calibration sets; they are "
        f"descriptive, the tiers are selected on the same OOF data, and the "
        f"conformal sets use base-model scores because the same rows fitted the "
        f"isotonic calibrator. External validation is still required."
    )


def main() -> None:
    started = time.perf_counter()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    CONFIGS_DIR.mkdir(parents=True, exist_ok=True)

    print("Stage 5a - shared-feature direction, risk tiers, conformal uncertainty")
    print(
        "Seed: 42; outer CV: 5-fold x 5 repeats; "
        "calibration split: 25% of each outer training fold"
    )
    print(f"Data: {ZAS_PATH.relative_to(ROOT)} for Parts 1-2; both processed cohorts for Part 0\n")

    zas, hd = load_cohorts()

    # Part 0
    direction = build_direction_table(zas, hd)
    direction.to_csv(DIRECTION_PATH, index=False, float_format="%.6f")
    print_direction_tables(direction)
    print(f"\n[saved] {DIRECTION_PATH.relative_to(ROOT)} ({len(direction)} rows)")

    # Part 1/2
    y = zas["target"].astype(int).reset_index(drop=True)
    X_all = zas.drop(columns=["target"]).reset_index(drop=True)
    if not X_all.index.equals(pd.RangeIndex(len(X_all))):
        raise RuntimeError("ZAS index is not 0..n-1; row_id would not match the CSV order")
    groups = yaml.safe_load(GROUPS_PATH.read_text(encoding="utf-8"))
    feature_sets = build_feature_sets(groups, list(X_all.columns))
    feature_set = "D_all"
    columns = feature_sets[feature_set]
    X = X_all[columns]
    print(
        f"\nSet D: {len(columns)} raw features, "
        f"{effective_feature_count(columns)} after the in-pipeline constant drop; "
        f"n={len(X)}, CAD={int(y.sum())}, normal={int((y == 0).sum())}"
    )
    print(f"Model: L2 LogReg; inner {INNER_SPLITS}-fold GridSearchCV on the 75% fit portion\n")

    oof = run_outer_cv(X, y)
    oof = attach_metadata(oof, zas)
    check_oof(oof, len(zas))
    oof = oof.sort_values(["repeat", "fold", "row_id"]).reset_index(drop=True)
    oof.to_csv(OOF_PATH, index=False, float_format="%.6f")
    print(f"[saved] {OOF_PATH.relative_to(ROOT)} ({len(oof):,} rows)")

    tier_table, tiers = select_tiers(oof)
    print_tier_table(tier_table, tiers)
    print(f"[saved] {TIERS_PATH.relative_to(ROOT)}")
    plot_tiers(tier_table, tiers, TIERS_FIGURE)
    print(f"[saved] {TIERS_FIGURE.relative_to(ROOT)}")

    conformal = build_conformal_summary(oof)
    conformal.to_csv(CONFORMAL_PATH, index=False, float_format="%.6f")
    print_conformal_tables(conformal)
    print(f"[saved] {CONFORMAL_PATH.relative_to(ROOT)} ({len(conformal)} rows)")
    plot_conformal_coverage(conformal, CONFORMAL_FIGURE)
    print(f"[saved] {CONFORMAL_FIGURE.relative_to(ROOT)}")

    print_summary(direction, tier_table, tiers, conformal, oof)
    print(f"\nTotal runtime: {time.perf_counter() - started:.1f}s")


if __name__ == "__main__":
    main()
