"""Stage 6c: faithfulness and stability checks for the SHAP explanations."""

from __future__ import annotations

import argparse
import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from src.cv import PARAM_GRIDS, SEED, build_pipeline, make_estimator
from src.shared import SharedFeatureBuilder, load_cohorts
from src.stage5b import (
    _aggregate_to_original,
    _encoded_feature_mapping,
    _positive_class_base,
    _positive_class_shap,
)
from src.stage6_common import (
    FIGURES,
    REPORTS,
    bootstrap_metric,
    check_data_hashes,
    compute_metrics,
    ensure_dirs,
    feature_groups,
    load_hd,
    load_zas,
    outer_splits,
    print_summary,
    print_table,
    set_d_columns,
    write_csv,
)

CACHE_PATH = REPORTS / "stage6_shap_values.csv"
FOLDS_PATH = REPORTS / "stage6_shap_folds.csv"


def load_cache():
    values = pd.read_csv(CACHE_PATH)
    folds = pd.read_csv(FOLDS_PATH)
    folds["best_params"] = folds["best_params"].map(json.loads)
    for column in ("row_id", "repeat", "fold", "split_index"):
        if column in values:
            values[column] = values[column].astype(int)
        if column in folds:
            folds[column] = folds[column].astype(int)
    return values, folds


def fit_fold(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_name: str,
    params: dict,
) -> Pipeline:
    pipeline = build_pipeline(model_name, X_train)
    if params:
        pipeline.set_params(**params)
    pipeline.fit(X_train, y_train)
    return pipeline


def fit_rows_for(train_index: np.ndarray, y: pd.Series, split_index: int) -> np.ndarray:
    """Match the Stage 5a/cache model: grid search on 75%, not the full train."""
    from sklearn.model_selection import train_test_split

    fit_index, _ = train_test_split(
        train_index,
        test_size=0.25,
        stratify=y.iloc[train_index],
        random_state=SEED + split_index,
    )
    return fit_index


def mode_or_median(train: pd.DataFrame) -> dict:
    result = {}
    for column in train.columns:
        series = train[column]
        if pd.api.types.is_numeric_dtype(series):
            result[column] = float(series.median())
        else:
            mode = series.mode(dropna=True)
            result[column] = mode.iloc[0] if len(mode) else series.iloc[0]
    return result


def mask_frame(frame: pd.DataFrame, features: list[str], replacements: dict) -> pd.DataFrame:
    masked = frame.copy()
    for feature in features:
        masked[feature] = replacements[feature]
    return masked


def deletion_analysis(X, y, values, folds) -> pd.DataFrame:
    features = [column for column in set_d_columns() if column != "Exertional CP"]
    splits = outer_splits(X, y)
    rows = []
    for model in ("logreg", "random_forest"):
        model_folds = folds[folds["model"] == model].sort_values("split_index")
        cache = values[values["model"] == model]
        for split_index, (train_index, test_index) in enumerate(splits):
            fold_row = model_folds[model_folds["split_index"] == split_index].iloc[0]
            fit_index = fit_rows_for(train_index, y, split_index)
            X_train = X.iloc[fit_index]
            y_train = y.iloc[fit_index]
            X_test = X.iloc[test_index]
            y_test = y.iloc[test_index].to_numpy()
            pipeline = fit_fold(X_train, y_train, model, fold_row["best_params"])
            test_cache = cache[
                (cache["repeat"] == split_index // 5)
                & (cache["fold"] == split_index % 5)
            ].sort_values("row_id")
            if len(test_cache) != len(X_test):
                raise RuntimeError("SHAP cache and fold rows do not align")
            importance = test_cache[features].abs().mean(axis=0)
            ranking = importance.sort_values(ascending=False).index.tolist()
            replacements = mode_or_median(X_train)
            rng = np.random.default_rng(SEED + split_index)
            baseline = compute_metrics(y_test, pipeline.predict_proba(X_test)[:, 1])["roc_auc"]
            for k in range(1, 11):
                top = ranking[:k]
                top_auc = compute_metrics(
                    y_test, pipeline.predict_proba(mask_frame(X_test, top, replacements))[:, 1]
                )["roc_auc"]
                least = ranking[-k:]
                least_auc = compute_metrics(
                    y_test, pipeline.predict_proba(mask_frame(X_test, least, replacements))[:, 1]
                )["roc_auc"]
                random_aucs = []
                for _ in range(50):
                    draw = rng.choice(features, size=k, replace=False).tolist()
                    random_aucs.append(
                        compute_metrics(
                            y_test,
                            pipeline.predict_proba(mask_frame(X_test, draw, replacements))[:, 1],
                        )["roc_auc"]
                    )
                rows.append(
                    {
                        "model": model,
                        "split_index": split_index,
                        "repeat": split_index // 5,
                        "fold": split_index % 5,
                        "k": k,
                        "baseline_auc": baseline,
                        "top_k_auc": top_auc,
                        "least_k_auc": least_auc,
                        "random_k_auc_mean": float(np.mean(random_aucs)),
                        "random_k_auc_low": float(np.percentile(random_aucs, 2.5)),
                        "random_k_auc_high": float(np.percentile(random_aucs, 97.5)),
                    }
                )
        print(f"[deletion] {model} done", flush=True)
    return pd.DataFrame(rows)


def summarise_deletion(raw: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, k), group in raw.groupby(["model", "k"]):
        for strategy in ("top_k_auc", "least_k_auc", "random_k_auc_mean"):
            values = group[strategy].to_numpy(dtype=float)
            low, high = np.percentile(values, [2.5, 97.5])
            rows.append(
                {
                    "model": model,
                    "k": int(k),
                    "strategy": strategy.replace("_k_auc_mean", "").replace("_k_auc", ""),
                    "mean_auc": float(np.mean(values)),
                    "ci_low": float(low),
                    "ci_high": float(high),
                    "n_folds": len(values),
                }
            )
    return pd.DataFrame(rows).sort_values(["model", "k", "strategy"]).reset_index(drop=True)


def shap_values_for_fitted(pipeline, X_train, X_test, features, model_name):
    prep = pipeline.named_steps["prep"]
    encoded_names, mapping = _encoded_feature_mapping(prep, features)
    train_transformed = pipeline[:-1].transform(X_train)
    test_transformed = pipeline[:-1].transform(X_test)
    if model_name == "logreg":
        import shap

        masker = shap.maskers.Independent(
            train_transformed, max_samples=len(train_transformed)
        )
        explainer = shap.LinearExplainer(pipeline.named_steps["model"], masker)
        raw = explainer.shap_values(test_transformed)
        base = _positive_class_base(explainer, model_name)
    else:
        import shap

        explainer = shap.TreeExplainer(pipeline.named_steps["model"])
        raw = explainer.shap_values(test_transformed)
        base = _positive_class_base(explainer, model_name)
    matrix = _positive_class_shap(raw)
    aggregated = _aggregate_to_original(matrix, encoded_names, mapping, features)
    return aggregated, base


def shuffle_analysis(X, y, values, folds) -> pd.DataFrame:
    features = [column for column in set_d_columns() if column != "Exertional CP"]
    splits = outer_splits(X, y)
    rows = []
    rng = np.random.default_rng(SEED + 6000)
    for model in ("logreg", "random_forest"):
        model_folds = folds[folds["model"] == model].sort_values("split_index")
        cache = values[values["model"] == model]
        for split_index, (train_index, test_index) in enumerate(splits):
            fold_row = model_folds[model_folds["split_index"] == split_index].iloc[0]
            fit_index = fit_rows_for(train_index, y, split_index)
            X_train = X.iloc[fit_index]
            X_test = X.iloc[test_index]
            y_train = y.iloc[fit_index].to_numpy()
            y_test = y.iloc[test_index].to_numpy()
            real_cache = cache[
                (cache["repeat"] == split_index // 5)
                & (cache["fold"] == split_index % 5)
            ].sort_values("row_id")
            real_ranking = (
                real_cache[features].abs().mean(axis=0).sort_values(ascending=False).index.tolist()
            )
            real_mean = real_cache[features].abs().mean(axis=0).to_numpy()
            for shuffle in range(5):
                shuffled = y_train.copy()
                rng.shuffle(shuffled)
                pipeline = fit_fold(
                    X_train,
                    pd.Series(shuffled, index=X_train.index),
                    model,
                    fold_row["best_params"],
                )
                p = pipeline.predict_proba(X_test)[:, 1]
                auc = compute_metrics(y_test, p)["roc_auc"] if len(np.unique(y_test)) == 2 else float("nan")
                aggregated, _ = shap_values_for_fitted(
                    pipeline, X_train, X_test, features, model
                )
                mean_abs = np.abs(aggregated).mean(axis=0)
                rho = spearmanr(real_mean, mean_abs).statistic
                shuffled_ranking = (
                    pd.Series(mean_abs, index=features).sort_values(ascending=False).index.tolist()
                )
                overlap = len(set(real_ranking[:10]) & set(shuffled_ranking[:10]))
                rows.append(
                    {
                        "model": model,
                        "split_index": split_index,
                        "repeat": split_index // 5,
                        "fold": split_index % 5,
                        "shuffle": shuffle,
                        "shuffled_auc": auc,
                        "spearman_vs_real": float(rho) if np.isfinite(rho) else float("nan"),
                        "top10_overlap": overlap,
                    }
                )
        print(f"[shuffle] {model} done", flush=True)
    return pd.DataFrame(rows)


def agreement_analysis(X, y, values, folds) -> pd.DataFrame:
    features = [column for column in set_d_columns() if column != "Exertional CP"]
    splits = outer_splits(X, y)
    rows = []
    for model in ("logreg", "random_forest"):
        model_folds = folds[folds["model"] == model].sort_values("split_index")
        cache = values[values["model"] == model]
        for split_index, (train_index, test_index) in enumerate(splits):
            fold_row = model_folds[model_folds["split_index"] == split_index].iloc[0]
            fit_index = fit_rows_for(train_index, y, split_index)
            X_train = X.iloc[fit_index]
            y_train = y.iloc[fit_index]
            X_test = X.iloc[test_index]
            y_test = y.iloc[test_index].to_numpy()
            pipeline = fit_fold(X_train, y_train, model, fold_row["best_params"])
            real_cache = cache[
                (cache["repeat"] == split_index // 5)
                & (cache["fold"] == split_index % 5)
            ].sort_values("row_id")
            real_mean = real_cache[features].abs().mean(axis=0).to_numpy()
            permutation = permutation_importance(
                pipeline,
                X_test,
                y_test,
                scoring="roc_auc",
                n_repeats=20,
                random_state=SEED,
                n_jobs=1,
            )
            # permutation_importance returns one value per raw column, while
            # the cached SHAP table drops the constant Exertional CP column.
            # Align through a named Series instead of assuming equal length.
            permutation_ranked = (
                pd.Series(permutation.importances_mean, index=X_test.columns)
                .reindex(features)
                .fillna(0.0)
                .to_numpy(dtype=float)
            )
            perm_rho = spearmanr(real_mean, permutation_ranked).statistic
            coef_rho = float("nan")
            if model == "logreg":
                prep = pipeline.named_steps["prep"]
                encoded_names, mapping = _encoded_feature_mapping(prep, features)
                coef = np.abs(pipeline.named_steps["model"].coef_[0])
                aggregated = np.zeros(len(features))
                positions = {feature: position for position, feature in enumerate(features)}
                for index, name in enumerate(encoded_names):
                    aggregated[positions[mapping[name]]] += coef[index]
                coef_rho = spearmanr(real_mean, aggregated).statistic
            rows.append(
                {
                    "model": model,
                    "split_index": split_index,
                    "repeat": split_index // 5,
                    "fold": split_index % 5,
                    "permutation_spearman": float(perm_rho) if np.isfinite(perm_rho) else float("nan"),
                    "coefficient_spearman": float(coef_rho) if np.isfinite(coef_rho) else float("nan"),
                }
            )
        print(f"[agreement] {model} done", flush=True)
    return pd.DataFrame(rows)


def shared_shap_ranking(pipeline, frame, feature_names):
    transformed = pipeline[:-1].transform(frame)
    import shap

    masker = shap.maskers.Independent(transformed, max_samples=len(transformed))
    explainer = shap.LinearExplainer(pipeline.named_steps["model"], masker)
    raw = explainer.shap_values(transformed)
    values = np.abs(np.asarray(raw))
    if values.ndim > 2:
        values = values[:, :, 1]
    return pd.Series(values.mean(axis=0), index=feature_names).sort_values(ascending=False)


def fit_shared(frame, labels):
    pipeline = Pipeline(
        [
            ("shared", SharedFeatureBuilder(include_stt=True)),
            ("impute", __import__("sklearn.impute", fromlist=["SimpleImputer"]).SimpleImputer(strategy="median")),
            ("scale", __import__("sklearn.preprocessing", fromlist=["StandardScaler"]).StandardScaler()),
            ("model", make_estimator("logreg")),
        ]
    )
    search = GridSearchCV(
        pipeline,
        PARAM_GRIDS["logreg"],
        scoring="roc_auc",
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED),
        refit=True,
        n_jobs=1,
        error_score="raise",
    )
    search.fit(frame, labels)
    return search.best_estimator_


def site_stability(X_zas, y_zas, X_hd, y_hd, site_hd) -> pd.DataFrame:
    from src.shared import SharedFeatureBuilder as Builder

    names = Builder(include_stt=True)._output_columns()
    zas_model = fit_shared(X_zas, y_zas)
    site_models = {}
    for site in ("cleveland", "hungarian", "switzerland", "va"):
        train_mask = site_hd != site
        site_models[site] = fit_shared(X_hd.loc[train_mask], y_hd.loc[train_mask])
    rows = []
    for site in ("cleveland", "hungarian", "switzerland", "va"):
        mask = site_hd == site
        frame = X_hd.loc[mask]
        zas_rank = shared_shap_ranking(zas_model, frame, names)
        site_rank = shared_shap_ranking(site_models[site], frame, names)
        rho = spearmanr(zas_rank.to_numpy(), site_rank.to_numpy()).statistic
        rows.append(
            {
                "comparison": f"ZAS vs LOSO {site}",
                "site": site,
                "spearman": float(rho) if np.isfinite(rho) else float("nan"),
                "top3_overlap": len(set(zas_rank.index[:3]) & set(site_rank.index[:3])),
                "n_features": len(names),
                "zas_top": ", ".join(zas_rank.index[:3]),
                "site_top": ", ".join(site_rank.index[:3]),
            }
        )
        for other in ("cleveland", "hungarian", "switzerland", "va"):
            if other <= site:
                continue
            other_rank = shared_shap_ranking(site_models[other], X_hd.loc[site_hd == other], names)
            # Compare on this site's rows for both models for a common target.
            other_on_site = shared_shap_ranking(site_models[other], frame, names)
            rho2 = spearmanr(site_rank.to_numpy(), other_on_site.to_numpy()).statistic
            rows.append(
                {
                    "comparison": f"LOSO {site} vs LOSO {other}",
                    "site": f"{site}/{other}",
                    "spearman": float(rho2) if np.isfinite(rho2) else float("nan"),
                    "top3_overlap": len(set(site_rank.index[:3]) & set(other_on_site.index[:3])),
                    "n_features": len(names),
                    "zas_top": "",
                    "site_top": "",
                }
            )
    return pd.DataFrame(rows)


def summarize_shuffle(raw: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, group in raw.groupby("model"):
        aucs = group["shuffled_auc"].to_numpy(dtype=float)
        rhos = group["spearman_vs_real"].to_numpy(dtype=float)
        low, high = np.percentile(aucs, [2.5, 97.5])
        rows.append(
            {
                "model": model,
                "mean_shuffled_auc": float(np.mean(aucs)),
                "auc_low": float(low),
                "auc_high": float(high),
                "mean_spearman": float(np.nanmean(rhos)),
                "mean_top10_overlap": float(group["top10_overlap"].mean()),
                "n_shuffles": len(group),
            }
        )
    return pd.DataFrame(rows)


def summarize_agreement(raw: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, group in raw.groupby("model"):
        for column, label in (
            ("permutation_spearman", "permutation importance"),
            ("coefficient_spearman", "standardized coefficients"),
        ):
            values = group[column].dropna().to_numpy(dtype=float)
            if not len(values):
                continue
            low, high = np.percentile(values, [2.5, 97.5])
            rows.append(
                {
                    "model": model,
                    "comparison": label,
                    "mean_spearman": float(np.mean(values)),
                    "ci_low": float(low),
                    "ci_high": float(high),
                    "n_folds": len(values),
                }
            )
    return pd.DataFrame(rows)


def plot_deletion(summary: pd.DataFrame, path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
    colors = {"top": "#C0392B", "random": "#777777", "least": "#2E86AB"}
    labels = {"top": "Top-k SHAP", "random": "Random-k", "least": "Least-k"}
    for axis, model in zip(axes, ("logreg", "random_forest")):
        subset = summary[summary["model"] == model]
        for strategy in ("top", "random", "least"):
            part = subset[subset["strategy"] == strategy].sort_values("k")
            axis.plot(part["k"], part["mean_auc"], marker="o", markersize=3, color=colors[strategy], label=labels[strategy])
            axis.fill_between(part["k"], part["ci_low"], part["ci_high"], color=colors[strategy], alpha=0.12)
        axis.set_xticks(range(1, 11))
        axis.set_xlabel("Features masked")
        axis.set_title("LogReg" if model == "logreg" else "RandomForest", fontsize=10)
        axis.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("ROC-AUC on masked test fold")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Deletion curve: does masking the top SHAP features hurt more than random?", fontsize=11)
    fig.text(0.01, 0.01, "Bands are 2.5-97.5 percentiles across the 25 outer folds. Masking is test-time only.", fontsize=7.5, color="#555555")
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_shuffle(raw: pd.DataFrame, summary: pd.DataFrame, path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))
    for model, group in raw.groupby("model"):
        axes[0].hist(group["shuffled_auc"], bins=20, alpha=0.55, label="LogReg" if model == "logreg" else "RandomForest")
    axes[0].axvline(0.5, color="#222222", linestyle="--", linewidth=1)
    axes[0].set_xlabel("AUC after shuffling training labels")
    axes[0].set_ylabel("Fold-shuffle count")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].set_title("Shuffled-label AUC", fontsize=10)
    for model, group in raw.groupby("model"):
        axes[1].scatter(
            group["shuffled_auc"],
            group["spearman_vs_real"],
            s=12,
            alpha=0.6,
            label="LogReg" if model == "logreg" else "RandomForest",
        )
    axes[1].axhline(0, color="#222222", linestyle="--", linewidth=1)
    axes[1].set_xlabel("Shuffled-label AUC")
    axes[1].set_ylabel("Spearman vs real SHAP ranking")
    axes[1].set_title("Ranking agreement after shuffle", fontsize=10)
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle("Negative control: shuffled labels should destroy both discrimination and ranking", fontsize=11)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-figures", action="store_true")
    parser.add_argument(
        "--reuse",
        action="store_true",
        help="reuse saved deletion/shuffle/agreement fold tables when present",
    )
    args = parser.parse_args()
    ensure_dirs()
    check_data_hashes()
    started = time.perf_counter()
    X, y, _ = load_zas()
    values, folds = load_cache()
    print("Stage 6c: faithfulness and stability")

    deletion_folds_path = REPORTS / "stage6c_deletion_folds.csv"
    if args.reuse and deletion_folds_path.exists():
        deletion_raw = pd.read_csv(deletion_folds_path)
        print("[deletion] reusing saved fold table", flush=True)
    else:
        deletion_raw = deletion_analysis(X, y, values, folds)
        write_csv(deletion_raw, deletion_folds_path)
    deletion = summarise_deletion(deletion_raw)
    write_csv(deletion, REPORTS / "stage6c_deletion.csv")

    shuffle_folds_path = REPORTS / "stage6c_shuffle_folds.csv"
    if args.reuse and shuffle_folds_path.exists():
        shuffle_raw = pd.read_csv(shuffle_folds_path)
        print("[shuffle] reusing saved fold table", flush=True)
    else:
        shuffle_raw = shuffle_analysis(X, y, values, folds)
        write_csv(shuffle_raw, shuffle_folds_path)
    shuffle_summary = summarize_shuffle(shuffle_raw)
    write_csv(shuffle_summary, REPORTS / "stage6c_shuffle.csv")

    agreement_folds_path = REPORTS / "stage6c_agreement_folds.csv"
    if args.reuse and agreement_folds_path.exists():
        agreement_raw = pd.read_csv(agreement_folds_path)
        print("[agreement] reusing saved fold table", flush=True)
    else:
        agreement_raw = agreement_analysis(X, y, values, folds)
        write_csv(agreement_raw, agreement_folds_path)
    agreement = summarize_agreement(agreement_raw)
    write_csv(agreement, REPORTS / "stage6c_importance_agreement.csv")

    X_zas, y_zas, _ = load_zas()
    X_hd, y_hd, site_hd = load_hd()
    site = site_stability(X_zas, y_zas, X_hd, y_hd, site_hd)
    write_csv(site, REPORTS / "stage6c_site_stability.csv")

    checks = []
    for model in ("logreg", "random_forest"):
        top10 = deletion[(deletion["model"] == model) & (deletion["k"] == 10) & (deletion["strategy"] == "top")].iloc[0]
        random10 = deletion[(deletion["model"] == model) & (deletion["k"] == 10) & (deletion["strategy"] == "random")].iloc[0]
        least10 = deletion[(deletion["model"] == model) & (deletion["k"] == 10) & (deletion["strategy"] == "least")].iloc[0]
        checks.append(
            {
                "check": f"deletion_top_vs_random_{model}",
                "value": top10["mean_auc"] - random10["mean_auc"],
                "passed": bool(top10["mean_auc"] < random10["mean_auc"]),
                "note": f"top {top10['mean_auc']:.3f}; random {random10['mean_auc']:.3f}; least {least10['mean_auc']:.3f}",
            }
        )
        shuffle_row = shuffle_summary[shuffle_summary["model"] == model].iloc[0]
        checks.append(
            {
                "check": f"shuffle_auc_contains_half_{model}",
                "value": shuffle_row["mean_shuffled_auc"],
                "passed": bool(shuffle_row["auc_low"] <= 0.5 <= shuffle_row["auc_high"]),
                "note": f"mean {shuffle_row['mean_shuffled_auc']:.3f} [{shuffle_row['auc_low']:.3f}, {shuffle_row['auc_high']:.3f}]",
            }
        )
        checks.append(
            {
                "check": f"shuffle_ranking_below_real_{model}",
                "value": shuffle_row["mean_spearman"],
                "passed": bool(shuffle_row["mean_spearman"] < 0.5),
                "note": f"mean Spearman {shuffle_row['mean_spearman']:.3f}",
            }
        )
        for _, row in agreement[agreement["model"] == model].iterrows():
            checks.append(
                {
                    "check": f"agreement_{model}_{row['comparison'].replace(' ', '_')}",
                    "value": row["mean_spearman"],
                    "passed": bool(row["mean_spearman"] > 0),
                    "note": f"mean Spearman {row['mean_spearman']:.3f} over {int(row['n_folds'])} folds",
                }
            )
    checks.append(
        {
            "check": "site_ranking_positive",
            "value": float(site["spearman"].mean()),
            "passed": bool(site["spearman"].mean() > 0),
            "note": "mean Spearman across LOSO comparisons",
        }
    )
    checks = pd.DataFrame(checks)
    write_csv(checks, REPORTS / "stage6c_checks.csv")

    if not args.skip_figures:
        plot_deletion(deletion, FIGURES / "deletion_curve.png")
        plot_shuffle(shuffle_raw, shuffle_summary, FIGURES / "shuffle_check.png")
        print(f"[saved] figures in {FIGURES.relative_to(REPORTS.parent)}")

    print_table("Deletion curve at k=10", deletion[deletion["k"] == 10])
    print_table("Shuffled-label negative control", shuffle_summary)
    print_table("Importance agreement", agreement)
    print_table("Site-stability ranking agreement", site)
    print_table("Checks", checks)
    print_summary(
        [
            "The deletion curve is the primary faithfulness test: top-k SHAP masking is compared with random-k and least-k masking on the same test folds.",
            "The label-shuffle negative control checks whether discrimination falls to chance and whether the SHAP ranking stops matching the real ranking.",
            "Permutation importance and standardized LogReg coefficients are compared with mean absolute SHAP; positive Spearman means the methods broadly agree.",
            "Site-stability compares the shared-feature LogReg ranking in the ZAS model with leave-one-site-out models; the feature space is small, so this is a direction check.",
            "Failed checks are reported as failed; no check is described as passed unless it actually ran.",
        ]
    )
    print(f"Total runtime: {time.perf_counter() - started:.1f}s")


if __name__ == "__main__":
    main()
