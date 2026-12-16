"""Stage 6f (part 1): exploratory data analysis and input bounds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.stage6_common import (
    CONFIGS,
    FIGURES,
    REPORTS,
    check_data_hashes,
    ensure_dirs,
    feature_groups,
    json_dump,
    load_hd,
    load_zas,
    print_summary,
    print_table,
    set_d_columns,
    write_csv,
)

BOUNDS_PATH = CONFIGS / "feature_bounds.json"


def class_balance() -> pd.DataFrame:
    X_zas, y_zas, _ = load_zas()
    del X_zas
    X_hd, y_hd, site_hd = load_hd()
    del X_hd
    rows = [
        {
            "dataset": "ZAS",
            "site": "all",
            "n": len(y_zas),
            "n_cad": int(y_zas.sum()),
            "n_normal": int((y_zas == 0).sum()),
            "prevalence": float(y_zas.mean()),
        }
    ]
    for site in ("cleveland", "hungarian", "switzerland", "va"):
        mask = site_hd == site
        y = y_hd[mask]
        rows.append(
            {
                "dataset": "HD",
                "site": site,
                "n": len(y),
                "n_cad": int(y.sum()),
                "n_normal": int((y == 0).sum()),
                "prevalence": float(y.mean()),
            }
        )
    mask = site_hd.notna()
    y = y_hd[mask]
    rows.append(
        {
            "dataset": "HD",
            "site": "pooled",
            "n": len(y),
            "n_cad": int(y.sum()),
            "n_normal": int((y == 0).sum()),
            "prevalence": float(y.mean()),
        }
    )
    return pd.DataFrame(rows)


def plot_balance(balance: pd.DataFrame, path: Path) -> None:
    subset = balance[balance["site"] != "pooled"]
    labels = [
        "ZAS" if row.dataset == "ZAS" else row.site.capitalize()
        for row in subset.itertuples()
    ]
    x = np.arange(len(subset))
    fig, axis = plt.subplots(figsize=(8.6, 4.2))
    axis.bar(x, subset["n_cad"], color="#C0392B", label="CAD")
    axis.bar(x, subset["n_normal"], bottom=subset["n_cad"], color="#2E86AB", label="Normal")
    for index, row in enumerate(subset.itertuples()):
        axis.text(index, row.n + 8, f"{row.prevalence:.1%}", ha="center", fontsize=8)
    axis.set_xticks(x)
    axis.set_xticklabels(labels)
    axis.set_ylabel("Patients")
    axis.set_title("Class balance by dataset and site (label above bar = CAD prevalence)", fontsize=10)
    axis.legend(frameon=False, fontsize=8)
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def top_shap_features(n: int = 12) -> list[str]:
    path = REPORTS / "stage6_shap_values.csv"
    if not path.exists():
        return list(set_d_columns())[:n]
    values = pd.read_csv(path)
    subset = values[(values["model"] == "logreg") & (values["repeat"] == 0)]
    features = [column for column in set_d_columns() if column in subset.columns]
    importance = subset[features].abs().mean(axis=0).sort_values(ascending=False)
    return importance.head(n).index.tolist()


def plot_distributions(X: pd.DataFrame, y: pd.Series, features: list[str], path: Path) -> None:
    rows = int(np.ceil(len(features) / 4))
    fig, axes = plt.subplots(rows, 4, figsize=(13.5, 3.1 * rows))
    axes = np.asarray(axes).reshape(-1)
    for axis, feature in zip(axes, features):
        series = X[feature]
        if pd.api.types.is_numeric_dtype(series):
            bins = min(20, max(5, series.nunique()))
            axis.hist(
                [series[y == 0].dropna(), series[y == 1].dropna()],
                bins=bins,
                color=["#2E86AB", "#C0392B"],
                label=["Normal", "CAD"],
                alpha=0.7,
            )
            axis.set_xlabel(feature, fontsize=8)
            axis.set_ylabel("Patients", fontsize=8)
        else:
            categories = list(series.dropna().unique())
            normal = series[y == 0].value_counts().reindex(categories).fillna(0)
            cad = series[y == 1].value_counts().reindex(categories).fillna(0)
            x = np.arange(len(categories))
            axis.bar(x - 0.2, normal, 0.4, color="#2E86AB", label="Normal")
            axis.bar(x + 0.2, cad, 0.4, color="#C0392B", label="CAD")
            axis.set_xticks(x)
            axis.set_xticklabels([str(item) for item in categories], fontsize=7, rotation=30)
            axis.set_ylabel("Patients", fontsize=8)
        axis.tick_params(labelsize=7)
        axis.set_title(feature, fontsize=9)
        axis.grid(axis="y", alpha=0.2)
    for axis in axes[len(features):]:
        axis.axis("off")
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper right", frameon=False, fontsize=8)
    fig.suptitle("Distributions of the 12 features with the largest mean |SHAP| (ZAS, repeat 0)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def numeric_columns(X: pd.DataFrame) -> list[str]:
    return [column for column in X.columns if pd.api.types.is_numeric_dtype(X[column])]


def plot_correlation(X: pd.DataFrame, path: Path) -> None:
    columns = numeric_columns(X)
    correlation = X[columns].corr(method="spearman")
    fig, axis = plt.subplots(figsize=(10.0, 8.2))
    image = axis.imshow(correlation.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    axis.set_xticks(np.arange(len(columns)))
    axis.set_xticklabels(columns, rotation=90, fontsize=6.5)
    axis.set_yticks(np.arange(len(columns)))
    axis.set_yticklabels(columns, fontsize=6.5)
    axis.set_title(
        "Spearman correlation, numeric ZAS features (categorical features omitted)", fontsize=10
    )
    fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def skew_table(X: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for column in numeric_columns(X):
        series = X[column].dropna()
        if not len(series):
            continue
        rows.append(
            {
                "feature": column,
                "n": len(series),
                "mean": float(series.mean()),
                "median": float(series.median()),
                "sd": float(series.std()),
                "min": float(series.min()),
                "max": float(series.max()),
                "skew": float(series.skew()),
                "flag_abs_skew_gt_1": bool(abs(float(series.skew())) > 1.0),
            }
        )
    return pd.DataFrame(rows).sort_values("skew", key=lambda values: values.abs(), ascending=False)


def plot_skew(skew: pd.DataFrame, path: Path) -> None:
    subset = skew.sort_values("skew")
    fig, axis = plt.subplots(figsize=(8.4, max(4.0, 0.24 * len(subset))))
    colours = ["#C0392B" if flag else "#2E86AB" for flag in subset["flag_abs_skew_gt_1"]]
    axis.barh(subset["feature"], subset["skew"], color=colours)
    axis.axvline(-1, color="#777777", linestyle="--", linewidth=1)
    axis.axvline(1, color="#777777", linestyle="--", linewidth=1)
    axis.set_xlabel("Skewness (red = |skew| > 1)")
    axis.set_title("Numeric feature skewness (ZAS)", fontsize=10)
    axis.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def build_bounds(X: pd.DataFrame, raw: pd.DataFrame) -> dict:
    modelling = set(set_d_columns()) - {"Exertional CP"}
    features = []
    for column in X.columns:
        series = X[column]
        missing = int(series.isna().sum())
        if pd.api.types.is_numeric_dtype(series):
            numeric = series.dropna().astype(float)
            entry = {
                "name": column,
                "kind": "numeric",
                "min": float(numeric.min()),
                "max": float(numeric.max()),
                "median": float(numeric.median()),
                "mean": float(numeric.mean()),
                "used_in_model": column in modelling,
                "n_missing": missing,
            }
        else:
            counts = series.dropna().astype(str).value_counts()
            entry = {
                "name": column,
                "kind": "categorical",
                "categories": sorted(counts.index.tolist()),
                "mode": str(counts.index[0]) if len(counts) else None,
                "used_in_model": column in modelling,
                "n_missing": missing,
            }
        features.append(entry)
    return {
        "source": "data/processed/zas_clean.csv, all 303 rows",
        "note": (
            "Input-validation ranges, not fitted model parameters. Numeric bounds are "
            "observed min/max; categorical values are the observed categories. "
            "'used_in_model' is false only for the constant Exertional CP."
        ),
        "n_rows": len(raw),
        "features": features,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-figures", action="store_true")
    args = parser.parse_args()
    ensure_dirs()
    check_data_hashes()
    X, y, raw = load_zas()

    balance = class_balance()
    write_csv(balance, REPORTS / "stage6f_eda.csv")

    skew = skew_table(X)
    write_csv(skew, REPORTS / "stage6f_skew.csv")

    bounds = build_bounds(X, raw)
    json_dump(bounds, BOUNDS_PATH)

    if not args.skip_figures:
        plot_balance(balance, FIGURES / "eda_class_balance.png")
        features = top_shap_features(12)
        plot_distributions(X, y, features, FIGURES / "eda_distributions.png")
        plot_correlation(X, FIGURES / "eda_correlation.png")
        plot_skew(skew, FIGURES / "eda_skew.png")
        print(f"[saved] figures in {FIGURES.relative_to(REPORTS.parent)}")

    print_table("Class balance", balance)
    print_table("Features with |skew| > 1", skew[skew["flag_abs_skew_gt_1"]])
    constant = [
        item["name"]
        for item in bounds["features"]
        if (item["kind"] == "numeric" and item["min"] == item["max"])
        or (item["kind"] == "categorical" and len(item["categories"]) == 1)
    ]
    flagged = int(skew["flag_abs_skew_gt_1"].sum())
    print_summary(
        [
            f"ZAS has {len(y)} patients and {int(y.sum())} CAD cases ({y.mean():.1%}); the four HD sites differ widely in size and prevalence.",
            f"The 12 features with the largest mean |SHAP| are shown by outcome; these are model-usage rankings, not causal effects.",
            f"{flagged} numeric features have |skew| > 1; the skew table is saved for review, and no transformation was added outside the existing pipelines.",
            f"The input bounds cover all {len(bounds['features'])} ZAS columns, with {len(constant)} constant column(s) kept visible but excluded from the model.",
            "EDA is descriptive; the cross-validated performance estimates are the only basis for model claims.",
        ]
    )


if __name__ == "__main__":
    main()
