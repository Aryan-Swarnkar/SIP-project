"""Shared utilities for Stage 6.

All data-dependent fitting in the stage scripts still happens inside sklearn
pipelines on training rows only.  This module only supplies deterministic
splits, metrics, bootstrap helpers, calibration helpers, tier selection and
display formatting.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FIGURES = ROOT / "figures"
CONFIGS = ROOT / "configs"
SITE = ROOT / "site"
MODELS = ROOT / "models"

SEED = 42
N_SPLITS = 5
N_REPEATS = 5
N_BOOTSTRAP = 1000
ALPHA = 0.10
THRESHOLD = 0.5
LOW_TARGET = 0.10
HIGH_TARGET = 0.90

METRICS = (
    "roc_auc",
    "pr_auc",
    "accuracy",
    "precision",
    "recall",
    "specificity",
    "f1",
    "brier",
)

METRIC_LABELS = {
    "roc_auc": "ROC-AUC",
    "pr_auc": "PR-AUC",
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall (sensitivity)",
    "specificity": "Specificity",
    "f1": "F1",
    "brier": "Brier score",
}

DOMAIN_ORDER = ("demographics", "symptoms_exam", "ecg", "lab_echo")
DOMAIN_LABELS = {
    "demographics": "Demographics",
    "symptoms_exam": "Symptoms/exam",
    "ecg": "ECG",
    "lab_echo": "Lab/echo",
}


def ensure_dirs() -> None:
    for path in (REPORTS, FIGURES, CONFIGS, SITE, MODELS):
        path.mkdir(parents=True, exist_ok=True)


def load_zas() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    frame = pd.read_csv(ROOT / "data" / "processed" / "zas_clean.csv")
    if list(frame.index) != list(range(len(frame))):
        frame = frame.reset_index(drop=True)
    y = frame["target"].astype(int)
    X = frame.drop(columns=["target"])
    return X, y, frame


def load_hd() -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    frame = pd.read_csv(ROOT / "data" / "processed" / "hd_clean.csv")
    if list(frame.index) != list(range(len(frame))):
        frame = frame.reset_index(drop=True)
    y = frame["target"].astype(int)
    site = frame["site"].astype(str)
    X = frame.drop(columns=["target", "site"])
    return X, y, site


def feature_groups() -> dict[str, list[str]]:
    import yaml

    return yaml.safe_load((CONFIGS / "feature_groups.yaml").read_text(encoding="utf-8"))


def set_d_columns() -> list[str]:
    groups = feature_groups()
    columns: list[str] = []
    for domain in DOMAIN_ORDER:
        columns.extend(groups[domain])
    return columns


def effective_features(columns: list[str] | None = None) -> list[str]:
    from src.cv import DROP_COLUMNS

    columns = set_d_columns() if columns is None else columns
    return [column for column in columns if column not in DROP_COLUMNS]


def feature_to_domain() -> dict[str, str]:
    groups = feature_groups()
    mapping: dict[str, str] = {}
    for domain in DOMAIN_ORDER:
        for feature in groups[domain]:
            mapping[feature] = domain
    return mapping


def outer_splits(X: pd.DataFrame, y: pd.Series) -> list[tuple[np.ndarray, np.ndarray]]:
    from sklearn.model_selection import RepeatedStratifiedKFold

    cv = RepeatedStratifiedKFold(
        n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED
    )
    splits = list(cv.split(X, y))
    if len(splits) != N_SPLITS * N_REPEATS:
        raise RuntimeError(f"expected 25 outer splits, got {len(splits)}")
    return splits


def split_signature(splits: list[tuple[np.ndarray, np.ndarray]]) -> pd.DataFrame:
    records = []
    for split_index, (_, test_index) in enumerate(splits):
        for row_id in test_index:
            records.append(
                {
                    "split_index": split_index,
                    "repeat": split_index // N_SPLITS,
                    "fold": split_index % N_SPLITS,
                    "row_id": int(row_id),
                }
            )
    return pd.DataFrame(records).sort_values(
        ["split_index", "row_id"], ignore_index=True
    )


def check_stage2_splits(splits: list[tuple[np.ndarray, np.ndarray]]) -> None:
    """Assert that the outer test assignments match Stage 2's saved OOF file."""
    path = REPORTS / "oof_predictions.csv"
    if not path.exists():
        return
    oof = pd.read_csv(path)
    stage2 = (
        oof[(oof["feature_set"] == "D_all") & (oof["model"] == "logreg")][
            ["row_id", "repeat", "fold"]
        ]
        .drop_duplicates()
        .sort_values(["repeat", "fold", "row_id"], ignore_index=True)
    )
    ours = split_signature(splits)[["row_id", "repeat", "fold"]].sort_values(
        ["repeat", "fold", "row_id"], ignore_index=True
    )
    if not stage2.equals(ours):
        raise RuntimeError("new outer splits do not match Stage 2")


def compute_metrics(y_true, y_prob, threshold: float = THRESHOLD) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    predicted = y_prob >= threshold
    positive = y_true == 1
    negative = ~positive
    tp = int(np.sum(predicted & positive))
    fn = int(np.sum(~predicted & positive))
    tn = int(np.sum(~predicted & negative))
    fp = int(np.sum(predicted & negative))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else float("nan")
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    both = len(np.unique(y_true)) == 2
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if both else float("nan"),
        "pr_auc": float(average_precision_score(y_true, y_prob)) if both else float("nan"),
        "accuracy": (tp + tn) / len(y_true),
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "brier": float(np.mean((y_prob - y_true) ** 2)),
        "tp": tp,
        "fn": fn,
        "tn": tn,
        "fp": fp,
    }


def patient_bootstrap_indices(
    patient_ids: np.ndarray, n_boot: int = N_BOOTSTRAP, seed: int = SEED
) -> list[np.ndarray]:
    """Resample patients and keep every row belonging to each sampled patient."""
    patient_ids = np.asarray(patient_ids)
    unique = np.unique(patient_ids)
    positions = {pid: np.flatnonzero(patient_ids == pid) for pid in unique}
    rng = np.random.default_rng(seed)
    draws: list[np.ndarray] = []
    for _ in range(n_boot):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        draws.append(np.concatenate([positions[pid] for pid in sampled]))
    return draws


def bootstrap_metric(
    y: np.ndarray,
    p: np.ndarray,
    patient_ids: np.ndarray,
    metric: str = "roc_auc",
    n_boot: int = N_BOOTSTRAP,
    seed: int = SEED,
) -> tuple[float, float, float, int]:
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    patient_ids = np.asarray(patient_ids)
    point = float(compute_metrics(y, p)[metric])
    draws = patient_bootstrap_indices(patient_ids, n_boot=n_boot, seed=seed)
    values = []
    for index in draws:
        yy = y[index]
        if len(np.unique(yy)) < 2:
            continue
        pp = p[index]
        values.append(float(compute_metrics(yy, pp)[metric]))
    if len(values) < max(100, int(0.5 * n_boot)):
        return point, float("nan"), float("nan"), len(values)
    low, high = np.percentile(values, [2.5, 97.5])
    return point, float(low), float(high), len(values)


def paired_bootstrap_difference(
    y: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    patient_ids: np.ndarray,
    metric: str = "roc_auc",
    n_boot: int = N_BOOTSTRAP,
    seed: int = SEED,
) -> dict:
    y = np.asarray(y, dtype=int)
    p_a = np.asarray(p_a, dtype=float)
    p_b = np.asarray(p_b, dtype=float)
    patient_ids = np.asarray(patient_ids)
    point = float(compute_metrics(y, p_a)[metric] - compute_metrics(y, p_b)[metric])
    draws = patient_bootstrap_indices(patient_ids, n_boot=n_boot, seed=seed)
    values = []
    for index in draws:
        yy = y[index]
        if len(np.unique(yy)) < 2:
            continue
        delta = compute_metrics(yy, p_a[index])[metric] - compute_metrics(
            yy, p_b[index]
        )[metric]
        values.append(float(delta))
    if not values:
        return {
            "difference": point,
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "p_value": float("nan"),
            "valid_draws": 0,
        }
    low, high = np.percentile(values, [2.5, 97.5])
    values_array = np.asarray(values)
    p_value = 2.0 * min(
        (np.sum(values_array <= 0) + 1) / (len(values_array) + 1),
        (np.sum(values_array >= 0) + 1) / (len(values_array) + 1),
    )
    return {
        "difference": point,
        "ci_low": float(low),
        "ci_high": float(high),
        "p_value": float(min(1.0, p_value)),
        "valid_draws": len(values),
    }


def nadeau_bengio(differences: np.ndarray, n_test: float, n_train: float) -> dict:
    """Corrected resampled t-test over repeated CV folds."""
    differences = np.asarray(differences, dtype=float)
    differences = differences[np.isfinite(differences)]
    j = len(differences)
    if j < 2:
        return {"mean": float("nan"), "t": float("nan"), "p_value": float("nan"), "df": j - 1}
    mean = float(differences.mean())
    variance = float(differences.var(ddof=1))
    corrected = (1.0 / j + n_test / max(n_train, 1.0)) * variance
    if corrected <= 0:
        return {
            "mean": mean,
            "t": float("nan"),
            "p_value": float("nan"),
            "df": j - 1,
        }
    t_value = mean / math.sqrt(corrected)
    try:
        from scipy.stats import t as student_t

        p_value = float(2.0 * student_t.sf(abs(t_value), df=j - 1))
    except Exception:
        p_value = float("nan")
    return {"mean": mean, "t": float(t_value), "p_value": p_value, "df": j - 1}


def logit(probability: np.ndarray | pd.Series) -> np.ndarray:
    p = np.clip(np.asarray(probability, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def calibration_slope_intercept(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    from sklearn.linear_model import LogisticRegression

    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    if len(np.unique(y)) < 2 or not np.all(np.isfinite(p)):
        return float("nan"), float("nan")
    model = LogisticRegression(C=np.inf, solver="lbfgs", max_iter=5000)
    try:
        model.fit(logit(p).reshape(-1, 1), y)
        return float(model.coef_[0, 0]), float(model.intercept_[0])
    except Exception:
        return float("nan"), float("nan")


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10, quantile: bool = False) -> float:
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    if quantile:
        edges = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
        if len(edges) < 2:
            return float("nan")
        labels = np.clip(np.digitize(p, edges[1:-1], right=True), 0, len(edges) - 2)
    else:
        labels = np.clip((p * bins).astype(int), 0, bins - 1)
    total = len(p)
    value = 0.0
    for label in np.unique(labels):
        mask = labels == label
        if not mask.any():
            continue
        value += mask.sum() / total * abs(float(p[mask].mean() - y[mask].mean()))
    return float(value)


def ece_bootstrap(
    y: np.ndarray,
    p: np.ndarray,
    patient_ids: np.ndarray,
    bins: int = 10,
    quantile: bool = False,
    n_boot: int = N_BOOTSTRAP,
    seed: int = SEED,
) -> tuple[float, float, float]:
    point = ece(y, p, bins=bins, quantile=quantile)
    draws = patient_bootstrap_indices(patient_ids, n_boot=n_boot, seed=seed)
    values = []
    for index in draws:
        if len(np.unique(y[index])) < 2:
            continue
        values.append(ece(y[index], p[index], bins=bins, quantile=quantile))
    values = [value for value in values if np.isfinite(value)]
    if len(values) < max(100, int(0.5 * n_boot)):
        return point, float("nan"), float("nan")
    low, high = np.percentile(values, [2.5, 97.5])
    return point, float(low), float(high)


def reliability_bins(
    y: np.ndarray, p: np.ndarray, bins: int = 10
) -> pd.DataFrame:
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    edges = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        labels = np.zeros(len(p), dtype=int)
        n_bins = 1
    else:
        labels = np.clip(np.digitize(p, edges[1:-1], right=True), 0, len(edges) - 2)
        n_bins = len(edges) - 1
    rows = []
    for label in range(n_bins):
        mask = labels == label
        if not mask.any():
            continue
        observed = y[mask]
        count = int(mask.sum())
        rate = float(observed.mean())
        low, high = wilson_interval(int(observed.sum()), count)
        rows.append(
            {
                "bin": label + 1,
                "n": count,
                "mean_predicted": float(p[mask].mean()),
                "observed_rate": rate,
                "observed_low": low,
                "observed_high": high,
            }
        )
    return pd.DataFrame(rows)


def wilson_interval(successes: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return float("nan"), float("nan")
    p = successes / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    low = max(0.0, centre - half)
    high = min(1.0, centre + half)
    # Wilson intervals contain p-hat mathematically; clamp away float overshoot
    # so error-bar code never sees observed_rate < observed_low.
    return min(low, p), max(high, p)


def conformal_qhat(scores: np.ndarray, alpha: float = ALPHA) -> float:
    scores = np.asarray(scores, dtype=float)
    n = len(scores)
    if n == 0:
        return float("nan")
    level = min(1.0, math.ceil((n + 1) * (1.0 - alpha)) / n)
    return float(np.quantile(scores, level, method="higher"))


def conformal_set(p: np.ndarray, q_hat: float) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(p, dtype=float)
    include_cad = (1.0 - p) <= q_hat
    include_normal = p <= q_hat
    sets = np.where(
        include_cad & include_normal,
        "both",
        np.where(include_cad, "CAD", np.where(include_normal, "Normal", "empty")),
    )
    uncertain = np.isin(sets, ["both", "empty"])
    return sets, uncertain


def tier_stats(patient: pd.DataFrame, low_cutoff: float, high_cutoff: float) -> pd.DataFrame:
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


def select_tier_pair(
    patient: pd.DataFrame, low_target: float = LOW_TARGET, high_target: float = HIGH_TARGET
) -> tuple[float, float, str]:
    """Stage 5a cutoff search: lowest rate <= 10%, highest rate >= 90%."""
    ordered = patient.sort_values("p").reset_index(drop=True)
    p = ordered["p"].to_numpy(dtype=float)
    y = ordered["y"].to_numpy(dtype=int)
    n = len(ordered)
    unique = np.unique(p)
    if len(unique) < 2:
        raise RuntimeError("cannot select tiers: all probabilities are identical")
    candidates = (unique[:-1] + unique[1:]) / 2.0
    low_options: list[tuple[float, float, int]] = []
    high_options: list[tuple[float, float, int]] = []
    for cutoff in candidates:
        low_n = int(np.searchsorted(p, cutoff, side="left"))
        if low_n:
            low_rate = float(y[:low_n].mean())
            if low_rate <= low_target:
                low_options.append((float(cutoff), low_rate, low_n))
        high_start = int(np.searchsorted(p, cutoff, side="left"))
        high_n = n - high_start
        if high_n:
            high_rate = float(y[high_start:].mean())
            if high_rate >= high_target:
                high_options.append((float(cutoff), high_rate, high_n))
    best_low = max(low_options, key=lambda item: item[0]) if low_options else None
    best_high = min(high_options, key=lambda item: item[0]) if high_options else None
    if best_low is not None and best_high is not None:
        low_cutoff, high_cutoff = best_low[0], best_high[0]
        if low_cutoff < high_cutoff:
            stats = tier_stats(patient, low_cutoff, high_cutoff)
            rates = stats["observed_rate"].to_numpy()
            if rates[0] < rates[1] < rates[2]:
                return low_cutoff, high_cutoff, "independent"
    best_pair = None
    best_score = None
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
            high_rate = float(y[high_start:].mean())
            moderate_rate = float(y[low_n:high_start].mean())
            score = (
                int(low_rate <= low_target)
                + int(high_rate >= high_target)
                + int(low_rate < moderate_rate < high_rate)
            )
            if best_score is None or score > best_score:
                best_score = score
                best_pair = (float(low_cutoff), float(high_cutoff))
    if best_pair is None:
        raise RuntimeError("could not find cutoffs that leave all three tiers non-empty")
    return best_pair[0], best_pair[1], "fallback"


def tier_for(p: float, low_cutoff: float, high_cutoff: float) -> str:
    if p < low_cutoff:
        return "Low"
    if p >= high_cutoff:
        return "High"
    return "Moderate"


def fmt(value, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "NA"
    return f"{float(value):.{digits}f}"


def fmt_ci(value, low, high, digits: int = 3) -> str:
    if low is None or high is None or not np.isfinite(low) or not np.isfinite(high):
        return f"{fmt(value, digits)} [NA]"
    return f"{fmt(value, digits)} [{fmt(low, digits)}, {fmt(high, digits)}]"


def print_table(title: str, frame: pd.DataFrame) -> None:
    print("\n" + "=" * 110)
    print(title)
    print("=" * 110)
    print(frame.to_string(index=False))


def print_summary(lines: list[str]) -> None:
    if len(lines) != 5:
        raise ValueError(f"summary must have exactly five lines, got {len(lines)}")
    print("\nFive-line summary")
    for index, line in enumerate(lines, 1):
        print(f"{index}. {line}")


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, float_format="%.9f")


def json_dump(payload, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_data_hashes() -> dict[str, str]:
    versions = (REPORTS / "versions.txt").read_text(encoding="utf-8")
    expected: dict[str, str] = {}
    for line in versions.splitlines():
        if "sha256=" not in line:
            continue
        name = line.split(": sha256=")[0].strip().replace("\\", "/")
        digest = line.split("sha256=")[1].split()[0]
        expected[name] = digest
    results = {}
    for name, digest in expected.items():
        path = ROOT / name
        actual = sha256(path)
        results[name] = actual
        if actual != digest:
            raise RuntimeError(f"data hash changed: {name}")
    return results
