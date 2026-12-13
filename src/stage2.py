"""Stage 2: domain ablation on Z-Alizadeh Sani with nested cross-validation.

Reads ONLY data/processed/zas_clean.csv. Heart Disease is untouched.

Outputs:
- reports/stage2_results.csv       model x feature_set x metric with 95% CI
- reports/oof_predictions.csv      every OOF probability (for calibration later)
- reports/figures/domain_ablation.png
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
from sklearn.metrics import average_precision_score, roc_auc_score

from src.cv import (
    FEATURE_SET_LABELS,
    MODEL_LABELS,
    MODEL_NAMES,
    N_REPEATS,
    SEED,
    build_feature_sets,
    effective_feature_count,
    run_nested_cv,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "zas_clean.csv"
GROUPS_PATH = ROOT / "configs" / "feature_groups.yaml"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
RESULTS_PATH = REPORTS_DIR / "stage2_results.csv"
OOF_PATH = REPORTS_DIR / "oof_predictions.csv"
FIGURE_PATH = FIGURES_DIR / "domain_ablation.png"

N_BOOTSTRAP = 1000
THRESHOLD = 0.5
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
PLOT_LABELS = {
    "A_demo_symptoms": "A\ndemo+symptoms",
    "B_plus_ecg": "B\n+ECG",
    "C_plus_lab_echo": "C\n+lab/echo",
    "D_all": "D\nall four",
}
PLOT_COLORS = ("#4C72B0", "#DD8452", "#55A868")


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """All requested metrics at a fixed 0.5 threshold."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    predicted = y_prob >= THRESHOLD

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
    both_classes = len(np.unique(y_true)) == 2

    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if both_classes else float("nan"),
        "pr_auc": float(average_precision_score(y_true, y_prob)) if both_classes else float("nan"),
        "accuracy": (tp + tn) / len(y_true),
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "brier": float(np.mean((y_prob - y_true) ** 2)),
    }


def bootstrap_cis(
    oof: pd.DataFrame,
    y_patient: np.ndarray,
    feature_sets: dict[str, list[str]],
    model_names: tuple[str, ...],
) -> tuple[dict, np.ndarray]:
    """Patient-level cluster bootstrap for every model x set x metric.

    WHY cluster: each patient contributes 5 predictions (one per repeat).
    Resampling individual rows would treat them as independent and make the
    CIs too narrow. We resample patients and keep all their repeats.
    """
    n_patients = len(y_patient)
    rng = np.random.default_rng(SEED)
    boot_patients = rng.integers(0, n_patients, size=(N_BOOTSTRAP, n_patients))
    boot_targets = [np.repeat(y_patient[index], N_REPEATS) for index in boot_patients]

    bootstrap_values: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    nan_fraction = 0.0

    for feature_set in feature_sets:
        for model_name in model_names:
            combo = oof[
                (oof["feature_set"] == feature_set) & (oof["model"] == model_name)
            ]
            matrix = (
                combo.pivot(index="row_id", columns="repeat", values="y_prob")
                .sort_index()
                .to_numpy()
            )
            if matrix.shape != (n_patients, N_REPEATS):
                raise RuntimeError(f"unexpected OOF matrix shape {matrix.shape}")

            draws = {metric: np.empty(N_BOOTSTRAP) for metric in METRICS}
            for index in range(N_BOOTSTRAP):
                probabilities = matrix[boot_patients[index]].reshape(-1)
                values = compute_metrics(boot_targets[index], probabilities)
                for metric in METRICS:
                    draws[metric][index] = values[metric]

            nan_fraction = max(
                nan_fraction,
                max(float(np.isnan(draws["roc_auc"]).mean()), float(np.isnan(draws["pr_auc"]).mean())),
            )
            bootstrap_values[(feature_set, model_name)] = draws

    if nan_fraction > 0.01:
        print(f"[warn] {nan_fraction:.1%} of bootstrap draws had a single class; CIs use valid draws.")
    return bootstrap_values, boot_patients


def build_results(
    oof: pd.DataFrame,
    bootstrap_values: dict,
    feature_sets: dict[str, list[str]],
    model_names: tuple[str, ...],
) -> pd.DataFrame:
    records = []
    for feature_set in feature_sets:
        for model_name in model_names:
            combo = oof[
                (oof["feature_set"] == feature_set) & (oof["model"] == model_name)
            ]
            point = compute_metrics(combo["y_true"].to_numpy(), combo["y_prob"].to_numpy())
            draws = bootstrap_values[(feature_set, model_name)]
            for metric in METRICS:
                values = draws[metric]
                valid = values[~np.isnan(values)]
                if len(valid):
                    low, high = np.percentile(valid, [2.5, 97.5])
                else:
                    low = high = float("nan")
                records.append(
                    {
                        "model": model_name,
                        "feature_set": feature_set,
                        "n_features": effective_feature_count(feature_sets[feature_set]),
                        "metric": metric,
                        "value": point[metric],
                        "ci_low": float(low),
                        "ci_high": float(high),
                    }
                )
    return pd.DataFrame(records)


def check_oof(oof: pd.DataFrame, n_patients: int, feature_sets: dict, model_names: tuple) -> None:
    """Fail loudly if any patient is missing or duplicated in any repeat."""
    expected = n_patients * N_REPEATS
    for feature_set in feature_sets:
        for model_name in model_names:
            part = oof[
                (oof["feature_set"] == feature_set) & (oof["model"] == model_name)
            ]
            if len(part) != expected:
                raise RuntimeError(f"{feature_set}/{model_name}: {len(part)} rows, expected {expected}")
            if part["row_id"].nunique() != n_patients:
                raise RuntimeError(f"{feature_set}/{model_name}: not all patients covered")
            per_repeat = part.groupby(["repeat", "row_id"]).size()
            if not (per_repeat == 1).all():
                raise RuntimeError(f"{feature_set}/{model_name}: duplicate predictions")
            if part["y_prob"].isna().any() or not part["y_prob"].between(0, 1).all():
                raise RuntimeError(f"{feature_set}/{model_name}: invalid probabilities")
            if (part.groupby("row_id")["y_true"].nunique() != 1).any():
                raise RuntimeError(f"{feature_set}/{model_name}: inconsistent labels")
    print(f"[check] OOF coverage OK: {n_patients} patients x {N_REPEATS} repeats x "
          f"{len(feature_sets)} sets x {len(model_names)} models")


def format_table(
    results: pd.DataFrame,
    metric: str,
    feature_sets: dict,
    model_names: tuple[str, ...],
) -> pd.DataFrame:
    subset = results[results["metric"] == metric]
    table = pd.DataFrame(index=list(feature_sets))
    table.index.name = "feature_set"
    for model_name in model_names:
        cells = []
        for feature_set in feature_sets:
            row = subset[
                (subset["feature_set"] == feature_set) & (subset["model"] == model_name)
            ].iloc[0]
            cells.append(f"{row['value']:.3f} [{row['ci_low']:.3f}, {row['ci_high']:.3f}]")
        table[MODEL_LABELS[model_name]] = cells
    return table


def plot_ablation(
    results: pd.DataFrame,
    feature_sets: dict,
    model_names: tuple[str, ...],
    path: Path,
) -> None:
    auc = results[results["metric"] == "roc_auc"]
    values = {
        model: [
            float(
                auc[(auc["feature_set"] == fs) & (auc["model"] == model)]["value"].iloc[0]
            )
            for fs in feature_sets
        ]
        for model in model_names
    }
    lows = {
        model: [
            float(
                auc[(auc["feature_set"] == fs) & (auc["model"] == model)]["ci_low"].iloc[0]
            )
            for fs in feature_sets
        ]
        for model in model_names
    }
    highs = {
        model: [
            float(
                auc[(auc["feature_set"] == fs) & (auc["model"] == model)]["ci_high"].iloc[0]
            )
            for fs in feature_sets
        ]
        for model in model_names
    }

    x = np.arange(len(feature_sets))
    width = 0.8 / len(model_names)
    figure, axis = plt.subplots(figsize=(9.5, 5.4))

    for index, model in enumerate(model_names):
        offset = (index - (len(model_names) - 1) / 2) * width
        heights = np.array(values[model])
        lower = np.maximum(heights - np.array(lows[model]), 0)
        upper = np.maximum(np.array(highs[model]) - heights, 0)
        bars = axis.bar(
            x + offset,
            heights,
            width,
            label=MODEL_LABELS[model],
            color=PLOT_COLORS[index % len(PLOT_COLORS)],
            yerr=np.vstack([lower, upper]),
            capsize=3,
            error_kw={"elinewidth": 1.0, "ecolor": "#333333"},
        )
        for bar, value in zip(bars, heights):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.012,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    axis.set_xticks(x)
    axis.set_xticklabels([PLOT_LABELS[name] for name in feature_sets])
    axis.set_xlabel("Feature set")
    axis.set_ylabel("ROC-AUC (pooled out-of-fold)")
    axis.set_title("Domain ablation - ROC-AUC with 95% bootstrap CI")
    bottom = max(0.5, min(min(lows[model]) for model in model_names) - 0.05)
    axis.set_ylim(bottom, 1.0)
    # Keep the legend outside the bars: inside placement obscures the low bars.
    axis.legend(
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        frameon=False,
        title="Model",
    )
    figure.text(
        0.01,
        0.01,
        "Error bars: 1000-resample patient-level cluster bootstrap. Y-axis starts below the lowest CI.",
        fontsize=8,
        color="#555555",
    )
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout(rect=(0, 0.03, 0.85, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=170)
    plt.close(figure)


def print_summary(
    results: pd.DataFrame,
    feature_sets: dict,
    model_names: tuple[str, ...],
) -> None:
    print("\n" + "=" * 90)
    print("STAGE 2 SUMMARY - pooled out-of-fold predictions (5 repeats), threshold 0.5")
    print("=" * 90)

    print("\nROC-AUC (95% patient-cluster bootstrap CI):")
    print(format_table(results, "roc_auc", feature_sets, model_names).to_string())

    print("\nBrier score, lower is better (95% CI):")
    print(format_table(results, "brier", feature_sets, model_names).to_string())

    auc = results[results["metric"] == "roc_auc"]
    lookup = {
        (row["feature_set"], row["model"]): (row["value"], row["ci_low"], row["ci_high"])
        for _, row in auc.iterrows()
    }

    best_set, best_model = max(
        ((fs, model) for fs in feature_sets for model in model_names),
        key=lambda pair: lookup[pair][0],
    )
    best_value, best_low, best_high = lookup[(best_set, best_model)]
    print(
        f"\nBest combination: {MODEL_LABELS[best_model]} on {FEATURE_SET_LABELS[best_set]} "
        f"- AUC {best_value:.3f} [{best_low:.3f}, {best_high:.3f}]"
    )

    def mean_delta(target: str) -> float:
        return float(
            np.mean(
                [
                    lookup[(target, model)][0] - lookup[("A_demo_symptoms", model)][0]
                    for model in model_names
                ]
            )
        )

    delta_b = mean_delta("B_plus_ecg")
    delta_c = mean_delta("C_plus_lab_echo")
    delta_d = mean_delta("D_all")
    mean_d = float(np.mean([lookup[("D_all", model)][0] for model in model_names]))
    min_d = min(lookup[("D_all", model)][0] for model in model_names)
    max_d = max(lookup[("D_all", model)][0] for model in model_names)
    noise = float(
        np.mean(
            [
                (lookup[("D_all", model)][2] - lookup[("D_all", model)][1]) / 2
                for model in model_names
            ]
        )
    )

    print("\n3-line plain-English summary:")
    print(
        f"1. Adding ECG to demographics+symptoms changes mean ROC-AUC by {delta_b:+.3f} "
        f"(A->B), while adding lab/echo instead changes it by {delta_c:+.3f} (A->C), "
        "averaged over the three models."
    )
    print(
        f"2. The full set D averages {mean_d:.3f} ROC-AUC (range {min_d:.3f}-{max_d:.3f}); "
        f"the best single combination is {MODEL_LABELS[best_model]} on "
        f"{FEATURE_SET_LABELS[best_set]} at {best_value:.3f}."
    )
    largest = max(abs(delta_b), abs(delta_c), abs(delta_d))
    if largest <= noise:
        print(
            f"3. All domain shifts are within the typical bootstrap half-width ({noise:.3f}), "
            "so this 303-patient ablation does not show a reliable gain from ECG or lab/echo."
        )
    else:
        print(
            f"3. The largest absolute mean shift is {largest:.3f}, about "
            f"{largest / noise:.1f}x the typical bootstrap half-width ({noise:.3f}); "
            "treat it as a candidate signal, not a confirmed gain."
        )


def main() -> None:
    started = time.perf_counter()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(DATA_PATH)
    y = data["target"].astype(int).reset_index(drop=True)
    X = data.drop(columns=["target"]).reset_index(drop=True)
    if not X.index.equals(pd.RangeIndex(len(X))):
        raise RuntimeError("X index is not 0..n-1; row_id would not match the CSV order")
    if sorted(y.unique()) != [0, 1]:
        raise RuntimeError(f"target must be 0/1, found {sorted(y.unique())}")

    groups = yaml.safe_load(GROUPS_PATH.read_text(encoding="utf-8"))
    feature_sets = build_feature_sets(groups, list(X.columns))

    print("Stage 2 - domain ablation on Z-Alizadeh Sani (nested CV)")
    print(f"Data: {DATA_PATH.relative_to(ROOT)} - {X.shape[0]} patients, "
          f"{X.shape[1]} features + target; {int(y.sum())} CAD / {int((y == 0).sum())} normal")
    print("Feature sets (after in-pipeline constant drop):")
    for name, columns in feature_sets.items():
        print(f"  {FEATURE_SET_LABELS[name]:<20} {effective_feature_count(columns):2d} features")
    print(f"Models: {', '.join(MODEL_LABELS[name] for name in MODEL_NAMES)}")
    print(f"Outer CV: {5}-fold x {N_REPEATS} repeats (seed {SEED}); "
          f"inner 3-fold grid search; scoring=roc_auc\n")

    oof = run_nested_cv(X, y, feature_sets)
    check_oof(oof, len(X), feature_sets, MODEL_NAMES)

    oof = oof.sort_values(
        ["feature_set", "model", "repeat", "fold", "row_id"]
    ).reset_index(drop=True)
    oof.to_csv(OOF_PATH, index=False, float_format="%.6f")
    print(f"[saved] {OOF_PATH.relative_to(ROOT)} ({len(oof):,} rows)")

    bootstrap_values, _ = bootstrap_cis(oof, y.to_numpy(), feature_sets, MODEL_NAMES)
    results = build_results(oof, bootstrap_values, feature_sets, MODEL_NAMES)
    results.to_csv(RESULTS_PATH, index=False, float_format="%.6f")
    print(f"[saved] {RESULTS_PATH.relative_to(ROOT)} ({len(results)} rows)")

    plot_ablation(results, feature_sets, MODEL_NAMES, FIGURE_PATH)
    print(f"[saved] {FIGURE_PATH.relative_to(ROOT)}")

    print_summary(results, feature_sets, MODEL_NAMES)
    print(f"\nTotal runtime: {time.perf_counter() - started:.1f}s")


if __name__ == "__main__":
    main()
