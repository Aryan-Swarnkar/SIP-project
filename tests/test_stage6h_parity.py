"""Stage 6h parity follow-up tests.

These tests close the parity gaps identified in the Stage 6h audit without
modifying ``src/`` or any existing test/report.

Checks 1 and 2 keep the requested 1e-6 tolerance and are strict xfails because
the original Stage 6g helper uses scikit-learn's default LBFGS tolerance
(``tol=1e-4``) and stops early; the Stage 6h Newton solver is the more accurate
side.  Check 1b, added after seeing the read-only probe, compares the fast
solver with the original helper logic refit at ``tol=1e-10``.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from src import stage6g, stage6h
from src.stage6_common import (
    REPORTS,
    calibration_slope_intercept,
    ece,
    logit,
    patient_bootstrap_indices,
)

CHECK_1_MODELS = ("logreg", "svm", "random_forest")
CALIBRATORS = ("none", "platt", "isotonic")
CHECK_3_MODELS = ("logreg", "svm", "random_forest")
CHECK_2_PAIRS = (("logreg", "platt"), ("svm", "isotonic"))
N_BOOT = 1000
SEED = 42
XF_TOL = 1e-6
TIGHT_TOL = 1e-8
CSV_TOL = 1e-12
XFAIL_REASON = (
    "original helper uses sklearn default tol=1e-4 and stops early; "
    "Stage 6h Newton solver is the more accurate side"
)


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(REPORTS / name)


@pytest.fixture(scope="module")
def coof() -> pd.DataFrame:
    return read("stage6h_oof_calibrated.csv")


@pytest.fixture(scope="module")
def calibration() -> pd.DataFrame:
    return read("stage6h_calibration.csv")


@pytest.fixture(scope="module")
def paired() -> pd.DataFrame:
    return read("stage6h_paired_brier.csv")


def calibrated_rows(
    coof: pd.DataFrame, model: str, calibrator: str
) -> pd.DataFrame:
    """Return calibrated OOF rows in Stage 6h report order."""
    return (
        coof[
            (coof["model"] == model)
            & (coof["calibrator"] == calibrator)
        ]
        .sort_values(["row_id", "repeat", "fold"])
        .reset_index(drop=True)
    )


def calibration_row(
    calibration: pd.DataFrame, model: str, calibrator: str
) -> pd.Series:
    rows = calibration[
        (calibration["model"] == model)
        & (calibration["calibrator"] == calibrator)
    ]
    assert len(rows) == 1
    return rows.iloc[0]


def ci_endpoints(values: list[float], n_boot: int) -> tuple[float, float]:
    """Match Stage 6h's finite-value percentile CI convention."""
    finite = np.asarray(
        [value for value in values if np.isfinite(value)], dtype=float
    )
    assert len(finite) >= max(100, int(0.5 * n_boot))
    low, high = np.percentile(finite, [2.5, 97.5])
    return float(low), float(high)


def reference_slope_intercept_tight(
    y: np.ndarray, p: np.ndarray, tol: float = 1e-10
) -> tuple[float, float]:
    """Original Stage 6g helper logic, refit with a tight LBFGS tolerance."""
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    if len(np.unique(y)) < 2 or not np.all(np.isfinite(p)):
        return float("nan"), float("nan")
    model = LogisticRegression(
        C=np.inf, solver="lbfgs", max_iter=10000, tol=tol
    )
    try:
        model.fit(logit(p).reshape(-1, 1), y)
        return float(model.coef_[0, 0]), float(model.intercept_[0])
    except Exception:
        return float("nan"), float("nan")


@pytest.mark.xfail(strict=True, reason=XFAIL_REASON)
def test_check1_fast_slope_matches_original_on_300_draws(
    coof: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check 1: fast solver vs original helper on the first 300 draws."""
    started = time.perf_counter()
    original_helper = calibration_slope_intercept
    fallback_calls = 0

    def counted_original(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
        nonlocal fallback_calls
        fallback_calls += 1
        return original_helper(y, p)

    monkeypatch.setattr(
        stage6h, "calibration_slope_intercept", counted_original
    )
    max_slope_gap = 0.0
    max_intercept_gap = 0.0
    for model in CHECK_1_MODELS:
        for calibrator in CALIBRATORS:
            rows = calibrated_rows(coof, model, calibrator)
            y = rows["y_true"].to_numpy(dtype=int)
            p = rows["p_cal"].to_numpy(dtype=float)
            ids = rows["row_id"].to_numpy(dtype=int)
            draws = patient_bootstrap_indices(
                ids, n_boot=N_BOOT, seed=SEED
            )[:300]
            valid = 0
            combo_slope_gap = 0.0
            combo_intercept_gap = 0.0
            for index in draws:
                yy = y[index]
                if len(np.unique(yy)) < 2:
                    continue
                pp = p[index]
                valid += 1
                fast_slope, fast_intercept = stage6h._fast_slope_intercept(
                    yy, pp
                )
                orig_slope, orig_intercept = original_helper(yy, pp)
                assert np.isfinite(fast_slope) and np.isfinite(fast_intercept)
                assert np.isfinite(orig_slope) and np.isfinite(orig_intercept)
                slope_gap = abs(fast_slope - orig_slope)
                intercept_gap = abs(fast_intercept - orig_intercept)
                combo_slope_gap = max(combo_slope_gap, slope_gap)
                combo_intercept_gap = max(
                    combo_intercept_gap, intercept_gap
                )
            assert valid == len(draws) == 300
            max_slope_gap = max(max_slope_gap, combo_slope_gap)
            max_intercept_gap = max(
                max_intercept_gap, combo_intercept_gap
            )
            print(
                f"[check 1] {model}/{calibrator}: valid={valid} "
                f"max_slope={combo_slope_gap:.6e} "
                f"max_intercept={combo_intercept_gap:.6e}"
            )
    elapsed = time.perf_counter() - started
    print(
        f"[check 1] fallback_calls={fallback_calls} "
        f"max_slope_gap={max_slope_gap:.6e} "
        f"max_intercept_gap={max_intercept_gap:.6e} "
        f"elapsed={elapsed:.2f}s"
    )
    assert max_slope_gap <= XF_TOL, (
        f"slope gap {max_slope_gap:.6e} exceeds {XF_TOL:.0e}"
    )
    assert max_intercept_gap <= XF_TOL, (
        f"intercept gap {max_intercept_gap:.6e} exceeds {XF_TOL:.0e}"
    )


@pytest.mark.xfail(
    strict=True,
    reason=(
        "tol=1e-10 LBFGS reference still stops early on ill-conditioned "
        "draws (max gap 1.36e-7); see check 1c"
    ),
)
def test_check1b_fast_slope_matches_tight_reference(
    coof: pd.DataFrame, calibration: pd.DataFrame
) -> None:
    """Check 1b (added after seeing the read-only probe).

    Added after seeing the 1b result: this check is strict-xfailed with the
    1e-8 assertion unchanged; see check 1c for the tighter reference.

    Compare ``_fast_slope_intercept`` with the original helper logic refit
    at ``tol=1e-10`` on the same 300 draws for all 9 model/calibrator pairs
    and on the 1,000-draw production slope/intercept CIs for
    logreg/platt and svm/isotonic.
    """
    started = time.perf_counter()
    max_draw_slope_gap = 0.0
    max_draw_intercept_gap = 0.0
    for model in CHECK_1_MODELS:
        for calibrator in CALIBRATORS:
            rows = calibrated_rows(coof, model, calibrator)
            y = rows["y_true"].to_numpy(dtype=int)
            p = rows["p_cal"].to_numpy(dtype=float)
            ids = rows["row_id"].to_numpy(dtype=int)
            draws = patient_bootstrap_indices(
                ids, n_boot=N_BOOT, seed=SEED
            )[:300]
            valid = 0
            combo_slope_gap = 0.0
            combo_intercept_gap = 0.0
            for index in draws:
                yy = y[index]
                if len(np.unique(yy)) < 2:
                    continue
                pp = p[index]
                valid += 1
                fast_slope, fast_intercept = stage6h._fast_slope_intercept(
                    yy, pp
                )
                tight_slope, tight_intercept = (
                    reference_slope_intercept_tight(yy, pp)
                )
                assert np.isfinite(fast_slope) and np.isfinite(fast_intercept)
                assert np.isfinite(tight_slope) and np.isfinite(tight_intercept)
                combo_slope_gap = max(
                    combo_slope_gap, abs(fast_slope - tight_slope)
                )
                combo_intercept_gap = max(
                    combo_intercept_gap, abs(fast_intercept - tight_intercept)
                )
            assert valid == len(draws) == 300
            max_draw_slope_gap = max(
                max_draw_slope_gap, combo_slope_gap
            )
            max_draw_intercept_gap = max(
                max_draw_intercept_gap, combo_intercept_gap
            )
            print(
                f"[check 1b 300] {model}/{calibrator}: valid={valid} "
                f"max_slope={combo_slope_gap:.6e} "
                f"max_intercept={combo_intercept_gap:.6e}"
            )

    max_prod_draw_slope_gap = 0.0
    max_prod_draw_intercept_gap = 0.0
    max_ci_fast_vs_tight_gap = 0.0
    max_ci_tight_vs_csv_gap = 0.0
    for model, calibrator in CHECK_2_PAIRS:
        rows = calibrated_rows(coof, model, calibrator)
        y = rows["y_true"].to_numpy(dtype=int)
        p = rows["p_cal"].to_numpy(dtype=float)
        ids = rows["row_id"].to_numpy(dtype=int)
        draws = patient_bootstrap_indices(
            ids, n_boot=N_BOOT, seed=SEED
        )
        fast_slopes: list[float] = []
        fast_intercepts: list[float] = []
        tight_slopes: list[float] = []
        tight_intercepts: list[float] = []
        valid = 0
        row_draw_slope_gap = 0.0
        row_draw_intercept_gap = 0.0
        for index in draws:
            yy = y[index]
            if len(np.unique(yy)) < 2:
                continue
            pp = p[index]
            valid += 1
            fast_slope, fast_intercept = stage6h._fast_slope_intercept(
                yy, pp
            )
            tight_slope, tight_intercept = reference_slope_intercept_tight(
                yy, pp
            )
            assert np.isfinite(fast_slope) and np.isfinite(fast_intercept)
            assert np.isfinite(tight_slope) and np.isfinite(tight_intercept)
            row_draw_slope_gap = max(
                row_draw_slope_gap, abs(fast_slope - tight_slope)
            )
            row_draw_intercept_gap = max(
                row_draw_intercept_gap,
                abs(fast_intercept - tight_intercept),
            )
            fast_slopes.append(float(fast_slope))
            fast_intercepts.append(float(fast_intercept))
            tight_slopes.append(float(tight_slope))
            tight_intercepts.append(float(tight_intercept))
        assert valid == len(draws) == N_BOOT
        max_prod_draw_slope_gap = max(
            max_prod_draw_slope_gap, row_draw_slope_gap
        )
        max_prod_draw_intercept_gap = max(
            max_prod_draw_intercept_gap, row_draw_intercept_gap
        )
        fast_slope_ci = ci_endpoints(fast_slopes, N_BOOT)
        fast_intercept_ci = ci_endpoints(fast_intercepts, N_BOOT)
        tight_slope_ci = ci_endpoints(tight_slopes, N_BOOT)
        tight_intercept_ci = ci_endpoints(tight_intercepts, N_BOOT)
        row = calibration_row(calibration, model, calibrator)
        csv_slope_ci = (
            float(row["calibration_slope_ci_low"]),
            float(row["calibration_slope_ci_high"]),
        )
        csv_intercept_ci = (
            float(row["calibration_intercept_ci_low"]),
            float(row["calibration_intercept_ci_high"]),
        )
        fast_vs_tight_gap = max(
            abs(fast_slope_ci[0] - tight_slope_ci[0]),
            abs(fast_slope_ci[1] - tight_slope_ci[1]),
            abs(fast_intercept_ci[0] - tight_intercept_ci[0]),
            abs(fast_intercept_ci[1] - tight_intercept_ci[1]),
        )
        tight_vs_csv_gap = max(
            abs(tight_slope_ci[0] - csv_slope_ci[0]),
            abs(tight_slope_ci[1] - csv_slope_ci[1]),
            abs(tight_intercept_ci[0] - csv_intercept_ci[0]),
            abs(tight_intercept_ci[1] - csv_intercept_ci[1]),
        )
        max_ci_fast_vs_tight_gap = max(
            max_ci_fast_vs_tight_gap, fast_vs_tight_gap
        )
        max_ci_tight_vs_csv_gap = max(
            max_ci_tight_vs_csv_gap, tight_vs_csv_gap
        )
        print(
            f"[check 1b prod] {model}/{calibrator}: valid={valid} "
            f"draw_slope={row_draw_slope_gap:.6e} "
            f"draw_intercept={row_draw_intercept_gap:.6e} "
            f"fast_vs_tight_ci={fast_vs_tight_gap:.6e} "
            f"tight_vs_csv_ci={tight_vs_csv_gap:.6e}"
        )

    elapsed = time.perf_counter() - started
    max_gap = max(
        max_draw_slope_gap,
        max_draw_intercept_gap,
        max_prod_draw_slope_gap,
        max_prod_draw_intercept_gap,
        max_ci_fast_vs_tight_gap,
        max_ci_tight_vs_csv_gap,
    )
    print(
        f"[check 1b] 300draw_slope={max_draw_slope_gap:.6e} "
        f"300draw_intercept={max_draw_intercept_gap:.6e} "
        f"prod_draw_slope={max_prod_draw_slope_gap:.6e} "
        f"prod_draw_intercept={max_prod_draw_intercept_gap:.6e} "
        f"ci_fast_vs_tight={max_ci_fast_vs_tight_gap:.6e} "
        f"ci_tight_vs_csv={max_ci_tight_vs_csv_gap:.6e} "
        f"max_gap={max_gap:.6e} elapsed={elapsed:.2f}s"
    )
    assert max_gap <= TIGHT_TOL, (
        f"tight-reference gap {max_gap:.6e} exceeds {TIGHT_TOL:.0e}"
    )


def _tight_reference_gaps(
    coof: pd.DataFrame,
    calibration: pd.DataFrame,
    tol: float,
    label: str,
) -> tuple[dict[str, float], float]:
    started = time.perf_counter()
    gaps = {
        "300draw_slope": 0.0,
        "300draw_intercept": 0.0,
        "prod_slope": 0.0,
        "prod_intercept": 0.0,
        "ci_fast_vs_tight": 0.0,
        "ci_tight_vs_csv": 0.0,
    }
    for model in CHECK_1_MODELS:
        for calibrator in CALIBRATORS:
            rows = calibrated_rows(coof, model, calibrator)
            y = rows["y_true"].to_numpy(dtype=int)
            p = rows["p_cal"].to_numpy(dtype=float)
            ids = rows["row_id"].to_numpy(dtype=int)
            draws = patient_bootstrap_indices(
                ids, n_boot=N_BOOT, seed=SEED
            )[:300]
            valid = 0
            combo_slope_gap = 0.0
            combo_intercept_gap = 0.0
            for index in draws:
                yy = y[index]
                if len(np.unique(yy)) < 2:
                    continue
                pp = p[index]
                valid += 1
                fast_slope, fast_intercept = stage6h._fast_slope_intercept(
                    yy, pp
                )
                tight_slope, tight_intercept = (
                    reference_slope_intercept_tight(yy, pp, tol=tol)
                )
                assert np.isfinite(fast_slope) and np.isfinite(fast_intercept)
                assert np.isfinite(tight_slope) and np.isfinite(tight_intercept)
                combo_slope_gap = max(
                    combo_slope_gap, abs(fast_slope - tight_slope)
                )
                combo_intercept_gap = max(
                    combo_intercept_gap, abs(fast_intercept - tight_intercept)
                )
            assert valid == len(draws) == 300
            gaps["300draw_slope"] = max(
                gaps["300draw_slope"], combo_slope_gap
            )
            gaps["300draw_intercept"] = max(
                gaps["300draw_intercept"], combo_intercept_gap
            )
            print(
                f"[{label} 300] {model}/{calibrator}: valid={valid} "
                f"max_slope={combo_slope_gap:.6e} "
                f"max_intercept={combo_intercept_gap:.6e}"
            )

    for model, calibrator in CHECK_2_PAIRS:
        rows = calibrated_rows(coof, model, calibrator)
        y = rows["y_true"].to_numpy(dtype=int)
        p = rows["p_cal"].to_numpy(dtype=float)
        ids = rows["row_id"].to_numpy(dtype=int)
        draws = patient_bootstrap_indices(
            ids, n_boot=N_BOOT, seed=SEED
        )
        fast_slopes: list[float] = []
        fast_intercepts: list[float] = []
        tight_slopes: list[float] = []
        tight_intercepts: list[float] = []
        valid = 0
        row_slope_gap = 0.0
        row_intercept_gap = 0.0
        for index in draws:
            yy = y[index]
            if len(np.unique(yy)) < 2:
                continue
            pp = p[index]
            valid += 1
            fast_slope, fast_intercept = stage6h._fast_slope_intercept(
                yy, pp
            )
            tight_slope, tight_intercept = reference_slope_intercept_tight(
                yy, pp, tol=tol
            )
            assert np.isfinite(fast_slope) and np.isfinite(fast_intercept)
            assert np.isfinite(tight_slope) and np.isfinite(tight_intercept)
            row_slope_gap = max(
                row_slope_gap, abs(fast_slope - tight_slope)
            )
            row_intercept_gap = max(
                row_intercept_gap, abs(fast_intercept - tight_intercept)
            )
            fast_slopes.append(float(fast_slope))
            fast_intercepts.append(float(fast_intercept))
            tight_slopes.append(float(tight_slope))
            tight_intercepts.append(float(tight_intercept))
        assert valid == len(draws) == N_BOOT
        gaps["prod_slope"] = max(gaps["prod_slope"], row_slope_gap)
        gaps["prod_intercept"] = max(
            gaps["prod_intercept"], row_intercept_gap
        )
        fast_slope_ci = ci_endpoints(fast_slopes, N_BOOT)
        fast_intercept_ci = ci_endpoints(fast_intercepts, N_BOOT)
        tight_slope_ci = ci_endpoints(tight_slopes, N_BOOT)
        tight_intercept_ci = ci_endpoints(tight_intercepts, N_BOOT)
        row = calibration_row(calibration, model, calibrator)
        csv_slope_ci = (
            float(row["calibration_slope_ci_low"]),
            float(row["calibration_slope_ci_high"]),
        )
        csv_intercept_ci = (
            float(row["calibration_intercept_ci_low"]),
            float(row["calibration_intercept_ci_high"]),
        )
        fast_vs_tight_gap = max(
            abs(fast_slope_ci[0] - tight_slope_ci[0]),
            abs(fast_slope_ci[1] - tight_slope_ci[1]),
            abs(fast_intercept_ci[0] - tight_intercept_ci[0]),
            abs(fast_intercept_ci[1] - tight_intercept_ci[1]),
        )
        tight_vs_csv_gap = max(
            abs(tight_slope_ci[0] - csv_slope_ci[0]),
            abs(tight_slope_ci[1] - csv_slope_ci[1]),
            abs(tight_intercept_ci[0] - csv_intercept_ci[0]),
            abs(tight_intercept_ci[1] - csv_intercept_ci[1]),
        )
        gaps["ci_fast_vs_tight"] = max(
            gaps["ci_fast_vs_tight"], fast_vs_tight_gap
        )
        gaps["ci_tight_vs_csv"] = max(
            gaps["ci_tight_vs_csv"], tight_vs_csv_gap
        )
        print(
            f"[{label} prod] {model}/{calibrator}: valid={valid} "
            f"draw_slope={row_slope_gap:.6e} "
            f"draw_intercept={row_intercept_gap:.6e} "
            f"fast_vs_tight_ci={fast_vs_tight_gap:.6e} "
            f"tight_vs_csv_ci={tight_vs_csv_gap:.6e}"
        )

    max_gap = max(gaps.values())
    elapsed = time.perf_counter() - started
    print(
        f"[{label}] 300draw_slope={gaps['300draw_slope']:.6e} "
        f"300draw_intercept={gaps['300draw_intercept']:.6e} "
        f"prod_slope={gaps['prod_slope']:.6e} "
        f"prod_intercept={gaps['prod_intercept']:.6e} "
        f"ci_fast_vs_tight={gaps['ci_fast_vs_tight']:.6e} "
        f"ci_tight_vs_csv={gaps['ci_tight_vs_csv']:.6e} "
        f"max_gap={max_gap:.6e} elapsed={elapsed:.2f}s"
    )
    return gaps, max_gap


@pytest.mark.xfail(
    strict=True,
    reason=(
        "LBFGS stalls at grad norm ~1e-5 on ill-conditioned draws at every "
        "tolerance 1e-10..1e-16; reference solver cannot reach 1e-8 "
        "(see check 1d)"
    ),
)
def test_check1c_fast_slope_matches_tighter_reference(
    coof: pd.DataFrame, calibration: pd.DataFrame
) -> None:
    """Check 1c (added after seeing the 1b result).

    Added after seeing the 1c result: this check is strict-xfailed with the
    1e-8 assertion unchanged; see check 1d for the independent solver.

    Same comparison as check 1b (same 300 draws for all 9 model/calibrator
    pairs plus the 1,000-draw production CIs for logreg/platt and
    svm/isotonic), but the reference LogisticRegression is refit at
    ``tol=1e-12`` with a large ``max_iter``.  Assert max abs gap <= 1e-8.
    """
    gaps, max_gap = _tight_reference_gaps(
        coof, calibration, tol=1e-12, label="check 1c"
    )
    assert max_gap <= TIGHT_TOL, (
        f"tighter-reference gap {max_gap:.6e} exceeds {TIGHT_TOL:.0e}; "
        f"components={gaps}"
    )


def logistic_gradient_norm(
    y: np.ndarray,
    p: np.ndarray,
    slope: float,
    intercept: float,
) -> float:
    """Norm of the unregularised logistic log-loss gradient at a solution."""
    y = np.asarray(y, dtype=int)
    x = logit(p)
    mu = expit(intercept + slope * x)
    gradient = np.array(
        [
            np.sum(mu - y),
            np.sum((mu - y) * x),
        ],
        dtype=float,
    )
    return float(np.linalg.norm(gradient))


def reference_slope_intercept_newton_cg(
    y: np.ndarray, p: np.ndarray
) -> tuple[float, float]:
    """Independent reference fit using Newton-CG, not LBFGS."""
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    if len(np.unique(y)) < 2 or not np.all(np.isfinite(p)):
        return float("nan"), float("nan")
    model = LogisticRegression(
        C=np.inf,
        solver="newton-cg",
        tol=1e-12,
        max_iter=1000,
    )
    try:
        model.fit(logit(p).reshape(-1, 1), y)
        return float(model.coef_[0, 0]), float(model.intercept_[0])
    except Exception:
        return float("nan"), float("nan")


def test_check1d_first_order_optimality_and_newton_cg_reference(
    coof: pd.DataFrame, calibration: pd.DataFrame
) -> None:
    """Check 1d (added after seeing the 1c result).

    (a) First-order optimality of the Stage 6h Newton solution on the first
    300 draws for all 9 model/calibrator pairs, with the original helper's
    gradient norm printed for comparison.
    (b) Independent Newton-CG reference on the same 300 draws and on the
    1,000-draw production CIs for logreg/platt and svm/isotonic.
    """
    started = time.perf_counter()
    max_fast_gradient = 0.0
    max_original_gradient = 0.0
    for model in CHECK_1_MODELS:
        for calibrator in CALIBRATORS:
            rows = calibrated_rows(coof, model, calibrator)
            y = rows["y_true"].to_numpy(dtype=int)
            p = rows["p_cal"].to_numpy(dtype=float)
            ids = rows["row_id"].to_numpy(dtype=int)
            draws = patient_bootstrap_indices(
                ids, n_boot=N_BOOT, seed=SEED
            )[:300]
            valid = 0
            combo_fast_gradient = 0.0
            combo_original_gradient = 0.0
            for index in draws:
                yy = y[index]
                if len(np.unique(yy)) < 2:
                    continue
                pp = p[index]
                valid += 1
                fast_slope, fast_intercept = stage6h._fast_slope_intercept(
                    yy, pp
                )
                orig_slope, orig_intercept = calibration_slope_intercept(
                    yy, pp
                )
                assert np.isfinite(fast_slope) and np.isfinite(fast_intercept)
                assert np.isfinite(orig_slope) and np.isfinite(orig_intercept)
                fast_gradient = logistic_gradient_norm(
                    yy, pp, fast_slope, fast_intercept
                )
                original_gradient = logistic_gradient_norm(
                    yy, pp, orig_slope, orig_intercept
                )
                combo_fast_gradient = max(
                    combo_fast_gradient, fast_gradient
                )
                combo_original_gradient = max(
                    combo_original_gradient, original_gradient
                )
            assert valid == len(draws) == 300
            max_fast_gradient = max(
                max_fast_gradient, combo_fast_gradient
            )
            max_original_gradient = max(
                max_original_gradient, combo_original_gradient
            )
            print(
                f"[check 1d grad] {model}/{calibrator}: "
                f"fast={combo_fast_gradient:.6e} "
                f"original={combo_original_gradient:.6e}"
            )
    print(
        f"[check 1d grad] max_fast={max_fast_gradient:.6e} "
        f"max_original={max_original_gradient:.6e} "
        f"elapsed={time.perf_counter() - started:.2f}s"
    )
    assert max_fast_gradient <= 1e-9, (
        f"fast-solver gradient {max_fast_gradient:.6e} exceeds 1e-9"
    )

    newton_started = time.perf_counter()
    max_300_slope = 0.0
    max_300_intercept = 0.0
    for model in CHECK_1_MODELS:
        for calibrator in CALIBRATORS:
            rows = calibrated_rows(coof, model, calibrator)
            y = rows["y_true"].to_numpy(dtype=int)
            p = rows["p_cal"].to_numpy(dtype=float)
            ids = rows["row_id"].to_numpy(dtype=int)
            draws = patient_bootstrap_indices(
                ids, n_boot=N_BOOT, seed=SEED
            )[:300]
            valid = 0
            combo_slope_gap = 0.0
            combo_intercept_gap = 0.0
            for draw_number, index in enumerate(draws):
                yy = y[index]
                if len(np.unique(yy)) < 2:
                    continue
                pp = p[index]
                valid += 1
                fast_slope, fast_intercept = stage6h._fast_slope_intercept(
                    yy, pp
                )
                newton_slope, newton_intercept = (
                    reference_slope_intercept_newton_cg(yy, pp)
                )
                if not (
                    np.isfinite(newton_slope)
                    and np.isfinite(newton_intercept)
                ):
                    fast_gradient = logistic_gradient_norm(
                        yy, pp, fast_slope, fast_intercept
                    )
                    raise AssertionError(
                        f"newton-cg failed on {model}/{calibrator} "
                        f"draw {draw_number}: "
                        f"gap=nan fast_grad={fast_gradient:.6e} "
                        f"newton_grad=nan"
                    )
                assert np.isfinite(fast_slope) and np.isfinite(fast_intercept)
                combo_slope_gap = max(
                    combo_slope_gap, abs(fast_slope - newton_slope)
                )
                combo_intercept_gap = max(
                    combo_intercept_gap,
                    abs(fast_intercept - newton_intercept),
                )
            assert valid == len(draws) == 300
            max_300_slope = max(max_300_slope, combo_slope_gap)
            max_300_intercept = max(
                max_300_intercept, combo_intercept_gap
            )
            print(
                f"[check 1d newton 300] {model}/{calibrator}: "
                f"max_slope={combo_slope_gap:.6e} "
                f"max_intercept={combo_intercept_gap:.6e}"
            )

    max_prod_slope = 0.0
    max_prod_intercept = 0.0
    max_ci_fast_vs_newton = 0.0
    max_ci_newton_vs_csv = 0.0
    for model, calibrator in CHECK_2_PAIRS:
        rows = calibrated_rows(coof, model, calibrator)
        y = rows["y_true"].to_numpy(dtype=int)
        p = rows["p_cal"].to_numpy(dtype=float)
        ids = rows["row_id"].to_numpy(dtype=int)
        draws = patient_bootstrap_indices(
            ids, n_boot=N_BOOT, seed=SEED
        )
        fast_slopes: list[float] = []
        fast_intercepts: list[float] = []
        newton_slopes: list[float] = []
        newton_intercepts: list[float] = []
        valid = 0
        row_slope_gap = 0.0
        row_intercept_gap = 0.0
        for draw_number, index in enumerate(draws):
            yy = y[index]
            if len(np.unique(yy)) < 2:
                continue
            pp = p[index]
            valid += 1
            fast_slope, fast_intercept = stage6h._fast_slope_intercept(
                yy, pp
            )
            newton_slope, newton_intercept = (
                reference_slope_intercept_newton_cg(yy, pp)
            )
            if not (
                np.isfinite(newton_slope)
                and np.isfinite(newton_intercept)
            ):
                fast_gradient = logistic_gradient_norm(
                    yy, pp, fast_slope, fast_intercept
                )
                raise AssertionError(
                    f"newton-cg failed on {model}/{calibrator} "
                    f"draw {draw_number}: "
                    f"gap=nan fast_grad={fast_gradient:.6e} "
                    f"newton_grad=nan"
                )
            assert np.isfinite(fast_slope) and np.isfinite(fast_intercept)
            row_slope_gap = max(
                row_slope_gap, abs(fast_slope - newton_slope)
            )
            row_intercept_gap = max(
                row_intercept_gap,
                abs(fast_intercept - newton_intercept),
            )
            fast_slopes.append(float(fast_slope))
            fast_intercepts.append(float(fast_intercept))
            newton_slopes.append(float(newton_slope))
            newton_intercepts.append(float(newton_intercept))
        assert valid == len(draws) == N_BOOT
        max_prod_slope = max(max_prod_slope, row_slope_gap)
        max_prod_intercept = max(
            max_prod_intercept, row_intercept_gap
        )
        fast_slope_ci = ci_endpoints(fast_slopes, N_BOOT)
        fast_intercept_ci = ci_endpoints(fast_intercepts, N_BOOT)
        newton_slope_ci = ci_endpoints(newton_slopes, N_BOOT)
        newton_intercept_ci = ci_endpoints(newton_intercepts, N_BOOT)
        row = calibration_row(calibration, model, calibrator)
        csv_slope_ci = (
            float(row["calibration_slope_ci_low"]),
            float(row["calibration_slope_ci_high"]),
        )
        csv_intercept_ci = (
            float(row["calibration_intercept_ci_low"]),
            float(row["calibration_intercept_ci_high"]),
        )
        fast_vs_newton_gap = max(
            abs(fast_slope_ci[0] - newton_slope_ci[0]),
            abs(fast_slope_ci[1] - newton_slope_ci[1]),
            abs(fast_intercept_ci[0] - newton_intercept_ci[0]),
            abs(fast_intercept_ci[1] - newton_intercept_ci[1]),
        )
        newton_vs_csv_gap = max(
            abs(newton_slope_ci[0] - csv_slope_ci[0]),
            abs(newton_slope_ci[1] - csv_slope_ci[1]),
            abs(newton_intercept_ci[0] - csv_intercept_ci[0]),
            abs(newton_intercept_ci[1] - csv_intercept_ci[1]),
        )
        max_ci_fast_vs_newton = max(
            max_ci_fast_vs_newton, fast_vs_newton_gap
        )
        max_ci_newton_vs_csv = max(
            max_ci_newton_vs_csv, newton_vs_csv_gap
        )
        print(
            f"[check 1d newton prod] {model}/{calibrator}: "
            f"draw_slope={row_slope_gap:.6e} "
            f"draw_intercept={row_intercept_gap:.6e} "
            f"fast_vs_newton_ci={fast_vs_newton_gap:.6e} "
            f"newton_vs_csv_ci={newton_vs_csv_gap:.6e}"
        )

    max_fast_gap = max(
        max_300_slope,
        max_300_intercept,
        max_prod_slope,
        max_prod_intercept,
        max_ci_fast_vs_newton,
    )
    elapsed = time.perf_counter() - newton_started
    print(
        f"[check 1d newton] 300draw_slope={max_300_slope:.6e} "
        f"300draw_intercept={max_300_intercept:.6e} "
        f"prod_slope={max_prod_slope:.6e} "
        f"prod_intercept={max_prod_intercept:.6e} "
        f"ci_fast_vs_newton={max_ci_fast_vs_newton:.6e} "
        f"ci_newton_vs_csv={max_ci_newton_vs_csv:.6e} "
        f"max_fast_gap={max_fast_gap:.6e} elapsed={elapsed:.2f}s"
    )
    assert max_fast_gap <= TIGHT_TOL, (
        f"newton-cg reference gap {max_fast_gap:.6e} exceeds "
        f"{TIGHT_TOL:.0e}"
    )


@pytest.mark.xfail(strict=True, reason=XFAIL_REASON)
def test_check2_production_ci_parity_with_original_helpers(
    coof: pd.DataFrame, calibration: pd.DataFrame
) -> None:
    """Check 2: production 1,000-draw CIs vs a slow original-helper loop."""
    started = time.perf_counter()
    max_gaps = {"slope": 0.0, "intercept": 0.0, "ece": 0.0}
    for model, calibrator in CHECK_2_PAIRS:
        rows = calibrated_rows(coof, model, calibrator)
        y = rows["y_true"].to_numpy(dtype=int)
        p = rows["p_cal"].to_numpy(dtype=float)
        ids = rows["row_id"].to_numpy(dtype=int)
        draws = patient_bootstrap_indices(
            ids, n_boot=N_BOOT, seed=SEED
        )
        values: dict[str, list[float]] = {
            "slope": [],
            "intercept": [],
            "ece": [],
        }
        valid = 0
        for index in draws:
            yy = y[index]
            if len(np.unique(yy)) < 2:
                continue
            pp = p[index]
            valid += 1
            slope, intercept = calibration_slope_intercept(yy, pp)
            values["slope"].append(float(slope))
            values["intercept"].append(float(intercept))
            values["ece"].append(
                float(ece(yy, pp, bins=stage6h.ECE_BINS, quantile=False))
            )
        assert valid == len(draws) == N_BOOT
        row = calibration_row(calibration, model, calibrator)
        columns = {
            "slope": (
                "calibration_slope_ci_low",
                "calibration_slope_ci_high",
            ),
            "intercept": (
                "calibration_intercept_ci_low",
                "calibration_intercept_ci_high",
            ),
            "ece": ("ece_10bin_ci_low", "ece_10bin_ci_high"),
        }
        for metric in ("slope", "intercept", "ece"):
            low, high = ci_endpoints(values[metric], N_BOOT)
            low_col, high_col = columns[metric]
            gap = max(
                abs(low - float(row[low_col])),
                abs(high - float(row[high_col])),
            )
            max_gaps[metric] = max(max_gaps[metric], gap)
            print(
                f"[check 2] {model}/{calibrator} {metric}: "
                f"gap={gap:.6e} ref=({low:.12g}, {high:.12g}) "
                f"csv=({float(row[low_col]):.12g}, "
                f"{float(row[high_col]):.12g})"
            )
    elapsed = time.perf_counter() - started
    max_gap = max(max_gaps.values())
    print(
        f"[check 2] slope={max_gaps['slope']:.6e} "
        f"intercept={max_gaps['intercept']:.6e} "
        f"ece={max_gaps['ece']:.6e} max_gap={max_gap:.6e} "
        f"elapsed={elapsed:.2f}s"
    )
    for metric, gap in max_gaps.items():
        assert gap <= XF_TOL, (
            f"{metric} CI gap {gap:.6e} exceeds {XF_TOL:.0e}"
        )


def test_check3_ece_ci_matches_stage6g_ece_bootstrap(
    coof: pd.DataFrame, calibration: pd.DataFrame
) -> None:
    """Check 3: Stage 6h ECE CIs vs Stage 6g's ece_bootstrap."""
    started = time.perf_counter()
    max_gap = 0.0
    for model in CHECK_3_MODELS:
        for calibrator in ("platt", "isotonic"):
            rows = calibrated_rows(coof, model, calibrator)
            y = rows["y_true"].to_numpy(dtype=int)
            p = rows["p_cal"].to_numpy(dtype=float)
            ids = rows["row_id"].to_numpy(dtype=int)
            _, low, high = stage6g.ece_bootstrap(
                y,
                p,
                ids,
                bins=stage6h.ECE_BINS,
                quantile=False,
                n_boot=N_BOOT,
                seed=SEED,
            )
            row = calibration_row(calibration, model, calibrator)
            gap = max(
                abs(float(low) - float(row["ece_10bin_ci_low"])),
                abs(float(high) - float(row["ece_10bin_ci_high"])),
            )
            max_gap = max(max_gap, gap)
            print(
                f"[check 3] {model}/{calibrator}: gap={gap:.6e} "
                f"stage6g=({float(low):.12g}, {float(high):.12g}) "
                f"csv=({float(row['ece_10bin_ci_low']):.12g}, "
                f"{float(row['ece_10bin_ci_high']):.12g})"
            )
    elapsed = time.perf_counter() - started
    print(f"[check 3] max_gap={max_gap:.6e} elapsed={elapsed:.2f}s")
    assert max_gap <= CSV_TOL, (
        f"ECE CI gap {max_gap:.6e} exceeds {CSV_TOL:.0e}"
    )


def test_check4_paired_brier_ci_independent_cluster_resampler(
    coof: pd.DataFrame, paired: pd.DataFrame
) -> None:
    """Check 4: independent cluster resampler for the paired Brier CI.

    This is a statistical, not exact, check: the test uses its own
    ``numpy.random.RandomState(2024)`` stream and 1,000 cluster draws of the
    303 patients (keeping all 5 repeat rows per sampled patient), so the
    percentile endpoints are compared to the saved CI within a Monte-Carlo
    tolerance of 0.002.
    """
    started = time.perf_counter()
    base = calibrated_rows(coof, "logreg", "platt")
    other = calibrated_rows(coof, "elasticnet", "platt")
    assert len(base) == len(other) == 1515
    for column in ("row_id", "repeat", "fold", "y_true"):
        assert np.array_equal(
            base[column].to_numpy(), other[column].to_numpy()
        )
    y = base["y_true"].to_numpy(dtype=int)
    p_logreg = base["p_cal"].to_numpy(dtype=float)
    p_elasticnet = other["p_cal"].to_numpy(dtype=float)
    ids = base["row_id"].to_numpy(dtype=int)
    unique_ids, counts = np.unique(ids, return_counts=True)
    assert len(unique_ids) == 303
    assert np.all(counts == 5)
    positions = {
        pid: np.flatnonzero(ids == pid) for pid in unique_ids
    }
    rng = np.random.RandomState(2024)
    differences: list[float] = []
    for _ in range(N_BOOT):
        sampled = rng.choice(unique_ids, size=len(unique_ids), replace=True)
        index = np.concatenate([positions[pid] for pid in sampled])
        yy = y[index]
        if len(np.unique(yy)) < 2:
            continue
        brier_logreg = float(
            np.mean((p_logreg[index] - yy) ** 2)
        )
        brier_elasticnet = float(
            np.mean((p_elasticnet[index] - yy) ** 2)
        )
        differences.append(brier_elasticnet - brier_logreg)
    assert len(differences) == N_BOOT
    low, high = np.percentile(differences, [2.5, 97.5])
    row = paired[
        (paired["calibrator"] == "platt")
        & (paired["model"] == "elasticnet")
    ]
    assert len(row) == 1
    row = row.iloc[0]
    csv_low = float(row["ci_low"])
    csv_high = float(row["ci_high"])
    low_gap = abs(float(low) - csv_low)
    high_gap = abs(float(high) - csv_high)
    max_gap = max(low_gap, high_gap)
    elapsed = time.perf_counter() - started
    print(
        f"[check 4] valid={len(differences)} "
        f"independent=({float(low):.12g}, {float(high):.12g}) "
        f"csv=({csv_low:.12g}, {csv_high:.12g}) "
        f"low_gap={low_gap:.6e} high_gap={high_gap:.6e} "
        f"max_gap={max_gap:.6e} elapsed={elapsed:.2f}s"
    )
    assert max_gap <= 0.002, (
        f"Monte-Carlo CI gap {max_gap:.6e} exceeds 0.002"
    )


def test_check5_auc_saturation_distinct_ci_exact_reference(
    coof: pd.DataFrame, calibration: pd.DataFrame
) -> None:
    """Check 5: exact live parity for AUC, saturation and distinct CIs.

    The slow reference uses ``roc_auc_score`` and the Stage 6h metric
    definitions on the same 1,000 patient-bootstrap draws.  Live Stage 6h
    recomputation must match exactly; saved CSV values are also checked at
    ``atol=1e-12`` because report CSVs are written with ``%.15g``.
    """
    started = time.perf_counter()
    max_live_gap = 0.0
    max_csv_gap = 0.0
    for model, calibrator in CHECK_2_PAIRS:
        rows = calibrated_rows(coof, model, calibrator)
        y = rows["y_true"].to_numpy(dtype=int)
        p_raw = rows["p_raw"].to_numpy(dtype=float)
        p_cal = rows["p_cal"].to_numpy(dtype=float)
        ids = rows["row_id"].to_numpy(dtype=int)
        draws = patient_bootstrap_indices(
            ids, n_boot=N_BOOT, seed=SEED
        )
        values: dict[str, list[float]] = {
            "auc_before": [],
            "auc_after": [],
            "saturation": [],
            "distinct": [],
        }
        valid = 0
        for index in draws:
            yy = y[index]
            if len(np.unique(yy)) < 2:
                continue
            valid += 1
            pr = p_raw[index]
            pc = p_cal[index]
            values["auc_before"].append(
                float(roc_auc_score(yy, pr))
            )
            values["auc_after"].append(
                float(roc_auc_score(yy, pc))
            )
            values["saturation"].append(
                float(
                    np.mean(
                        (pc < stage6h.SATURATION_LOW)
                        | (pc > stage6h.SATURATION_HIGH)
                    )
                )
            )
            values["distinct"].append(float(np.unique(pc).size))
        assert valid == len(draws) == N_BOOT
        live = stage6h.calibration_bootstrap(
            y,
            p_raw,
            p_cal,
            ids,
            n_boot=N_BOOT,
            seed=SEED,
        )
        row = calibration_row(calibration, model, calibrator)
        columns = {
            "auc_before": (
                "roc_auc_before_ci_low",
                "roc_auc_before_ci_high",
            ),
            "auc_after": (
                "roc_auc_after_ci_low",
                "roc_auc_after_ci_high",
            ),
            "saturation": (
                "saturation_rate_ci_low",
                "saturation_rate_ci_high",
            ),
            "distinct": (
                "n_distinct_p_cal_ci_low",
                "n_distinct_p_cal_ci_high",
            ),
        }
        for metric in ("auc_before", "auc_after", "saturation", "distinct"):
            ref_low, ref_high = ci_endpoints(values[metric], N_BOOT)
            low_col, high_col = columns[metric]
            live_low = float(live[low_col])
            live_high = float(live[high_col])
            csv_low = float(row[low_col])
            csv_high = float(row[high_col])
            live_gap = max(
                abs(ref_low - live_low), abs(ref_high - live_high)
            )
            csv_gap = max(
                abs(ref_low - csv_low), abs(ref_high - csv_high)
            )
            max_live_gap = max(max_live_gap, live_gap)
            max_csv_gap = max(max_csv_gap, csv_gap)
            print(
                f"[check 5] {model}/{calibrator} {metric}: "
                f"live_gap={live_gap:.6e} csv_gap={csv_gap:.6e}"
            )
            assert ref_low == live_low
            assert ref_high == live_high
            assert np.allclose(
                [ref_low, ref_high],
                [csv_low, csv_high],
                rtol=0.0,
                atol=CSV_TOL,
            )
    elapsed = time.perf_counter() - started
    print(
        f"[check 5] max_live_gap={max_live_gap:.6e} "
        f"max_csv_gap={max_csv_gap:.6e} elapsed={elapsed:.2f}s"
    )
    assert max_live_gap == 0.0
    assert max_csv_gap <= CSV_TOL
