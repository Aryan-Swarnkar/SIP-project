#!/usr/bin/env python
"""Build site/data.js from the project's existing report files.

Run from anywhere:

    python site/build_data.py

The script reads only files under reports/ and configs/. It does not modify
any modelling output. Missing optional files are recorded as unavailable so
the page can hide the matching section instead of printing a placeholder.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
SITE = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"

MODEL_ORDER = ["logreg", "random_forest", "xgboost"]
MODEL_LABELS = {
    "logreg": "Logistic regression",
    "random_forest": "Random forest",
    "xgboost": "XGBoost",
}
MODEL_SHORT = {
    "logreg": "LogReg",
    "random_forest": "Random forest",
    "xgboost": "XGBoost",
}
METRIC_ORDER = [
    "roc_auc",
    "pr_auc",
    "accuracy",
    "precision",
    "recall",
    "specificity",
    "f1",
    "brier",
]
METRIC_LABELS = {
    "roc_auc": "ROC-AUC",
    "pr_auc": "PR-AUC",
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "specificity": "Specificity",
    "f1": "F1",
    "brier": "Brier score",
}
FEATURE_SET_LABELS = {
    "A_demo_symptoms": "A · Demographics + symptoms",
    "B_plus_ecg": "B · Plus ECG",
    "C_plus_lab_echo": "C · Plus lab and echo",
    "D_all": "D · All four domains",
}
SITE_LABELS = {
    "zas": "ZAS",
    "cleveland": "Cleveland",
    "hungarian": "Hungarian",
    "switzerland": "Switzerland",
    "va": "VA",
    "pooled": "Pooled HD",
    "pooled_hd": "Pooled HD",
}
VARIANT_ORDER = [
    "CORRECT",
    "SMOTE_IN_FOLDS",
    "WRONG_SMOTE_FIRST",
    "WRONG_SELECT_FIRST",
    "WRONG_BOTH",
]
VARIANT_LABELS = {
    "CORRECT": "Correct nested CV",
    "SMOTE_IN_FOLDS": "SMOTE inside folds",
    "WRONG_SMOTE_FIRST": "SMOTE before split",
    "WRONG_SELECT_FIRST": "Select before split",
    "WRONG_BOTH": "Select + SMOTE before split",
}
VARIANT_SHORT = {
    "CORRECT": "Correct",
    "SMOTE_IN_FOLDS": "SMOTE in folds",
    "WRONG_SMOTE_FIRST": "SMOTE first",
    "WRONG_SELECT_FIRST": "Select first",
    "WRONG_BOTH": "Both first",
}
VARIANT_NOTES = {
    "CORRECT": "The reference: everything is fitted inside the training fold.",
    "SMOTE_IN_FOLDS": "Valid sensitivity check. Synthetic rows stay in the training fold.",
    "WRONG_SMOTE_FIRST": "Deliberately leaky. Synthetic copies of test rows are scored.",
    "WRONG_SELECT_FIRST": "Deliberately leaky. Feature selection sees all labels first.",
    "WRONG_BOTH": "Deliberately leaky. Selection and SMOTE both run before the split.",
}

LEAK_COLUMNS = ["LAD", "LCX", "RCA", "Cath"]

SHARED_LABELS = {
    "age": "Age",
    "sex": "Sex (male)",
    "sbp": "Systolic BP",
    "high_fbs": "High fasting sugar",
    "typical_cp": "Typical chest pain",
}


def read_csv(name: str) -> pd.DataFrame | None:
    path = REPORTS / name
    if not path.exists():
        return None
    return pd.read_csv(path)


def clean(value):
    """JSON-safe conversion for pandas/numpy values."""
    if value is None:
        return None
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if hasattr(value, "item"):
        try:
            value = value.item()
        except Exception:
            pass
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def rows(df: pd.DataFrame | None, columns: list[str] | None = None) -> list[dict]:
    if df is None:
        return []
    use = df if columns is None else df[columns]
    return [
        {key: clean(value) for key, value in record.items()}
        for record in use.to_dict(orient="records")
    ]


def order_by(values, order):
    return sorted(values, key=lambda value: order.index(value) if value in order else 999)


# ---------------------------------------------------------------- baseline ---
s2 = read_csv("stage2_results.csv")
baseline = {"available": False, "metrics": [], "models": [], "rows": []}
ablation = {"available": False, "featureSets": [], "models": [], "rows": [], "shifts": []}
if s2 is not None:
    baseline["available"] = True
    baseline["metrics"] = [
        {"id": metric, "label": METRIC_LABELS.get(metric, metric)}
        for metric in METRIC_ORDER
        if metric in set(s2["metric"])
    ]
    baseline["models"] = [
        {"id": model, "label": MODEL_LABELS[model], "short": MODEL_SHORT[model]}
        for model in MODEL_ORDER
        if model in set(s2["model"])
    ]
    d_all = s2[s2["feature_set"] == "D_all"]
    baseline["rows"] = rows(
        d_all,
        ["model", "metric", "value", "ci_low", "ci_high"],
    )

    auc = s2[s2["metric"] == "roc_auc"]
    feature_sets = []
    for feature_set in ["A_demo_symptoms", "B_plus_ecg", "C_plus_lab_echo", "D_all"]:
        subset = auc[auc["feature_set"] == feature_set]
        if subset.empty:
            continue
        first = subset.iloc[0]
        feature_sets.append(
            {
                "id": feature_set,
                "label": FEATURE_SET_LABELS.get(feature_set, feature_set),
                "nFeatures": int(first["n_features"]),
            }
        )
    ablation["available"] = bool(feature_sets)
    ablation["featureSets"] = feature_sets
    ablation["models"] = baseline["models"]
    ablation["rows"] = rows(
        auc,
        ["feature_set", "model", "value", "ci_low", "ci_high"],
    )

    # Model-averaged AUC by feature set, and the shift from set A.
    averages = []
    for feature_set in feature_sets:
        subset = auc[auc["feature_set"] == feature_set["id"]]
        averages.append(
            {
                "id": feature_set["id"],
                "mean": float(subset["value"].mean()),
            }
        )
    base_mean = next((item["mean"] for item in averages if item["id"] == "A_demo_symptoms"), None)
    ablation["shifts"] = [
        {
            "id": item["id"],
            "label": next(
                (feature_set["label"] for feature_set in feature_sets if feature_set["id"] == item["id"]),
                item["id"],
            ),
            "shift": item["mean"] - base_mean if base_mean is not None else None,
        }
        for item in averages
        if item["id"] != "A_demo_symptoms"
    ]
    ablation["meanHalfWidth"] = float(
        ((auc["ci_high"] - auc["ci_low"]) / 2).mean()
    )
    ablation["baseMean"] = base_mean

# ---------------------------------------------------------------- leakage ----
stage3 = read_csv("stage3_results.csv")
stage3i = read_csv("stage3_inflation.csv")
leakage = {
    "available": False,
    "variants": [],
    "metrics": [],
    "models": [],
    "rows": [],
    "inflation": [],
}
if stage3 is not None:
    audit_metrics = ["roc_auc", "accuracy", "recall"]
    stage3 = stage3[stage3["metric"].isin(audit_metrics)].copy()
    leakage["available"] = True
    variants = []
    for variant in VARIANT_ORDER:
        subset = stage3[stage3["variant"] == variant]
        if subset.empty:
            continue
        first = subset.iloc[0]
        variants.append(
            {
                "id": variant,
                "label": VARIANT_LABELS.get(variant, variant),
                "short": VARIANT_SHORT.get(variant, variant),
                "leaky": bool(first["leaky"]),
                "note": VARIANT_NOTES.get(variant, ""),
                "order": str(first["pipeline_order"]),
            }
        )
    leakage["variants"] = variants
    leakage["wrongCount"] = sum(1 for variant in variants if variant["leaky"])
    leakage["metrics"] = [
        {"id": metric, "label": METRIC_LABELS[metric]} for metric in audit_metrics
    ]
    leakage["models"] = [
        {"id": model, "label": MODEL_SHORT[model]} for model in MODEL_ORDER
    ]
    leakage["rows"] = rows(
        stage3,
        ["variant", "model", "metric", "value", "ci_low", "ci_high"],
    )

if stage3i is not None:
    stage3i = stage3i[stage3i["metric"].isin(["roc_auc", "accuracy", "recall"])].copy()
    leakage["inflation"] = rows(
        stage3i,
        [
            "wrong_variant",
            "model",
            "metric",
            "correct_value",
            "wrong_value",
            "inflation",
            "ci_low",
            "ci_high",
            "paired",
            "ci_method",
        ],
    )

# --------------------------------------------------------------- external ----
stage4 = read_csv("stage4_results.csv")
shared_dir = read_csv("shared_feature_direction.csv")
external = {
    "available": False,
    "sites": [],
    "rows": [],
    "mean": None,
    "min": None,
    "max": None,
    "meanReliable": None,
    "pooled": None,
}
shared = {
    "available": False,
    "sites": [],
    "features": [],
    "rows": [],
    "chestPain": [],
}
if stage4 is not None:
    sites = []
    for site in ["cleveland", "hungarian", "switzerland", "va"]:
        subset = stage4[
            (stage4["experiment"] == "A")
            & (stage4["feature_set"] == "core5")
            & (stage4["model"] == "logreg")
            & (stage4["target"] == site)
        ]
        if subset.empty:
            continue
        row = subset.iloc[0]
        sites.append(
            {
                "site": site,
                "label": SITE_LABELS[site],
                "n": int(row["n"]),
                "nEvents": int(row["n_events"]),
                "nNormals": int(row["n_normals"]),
                "observedRate": clean(row["observed_rate"]),
                "meanPredicted": clean(row["mean_predicted"]),
                "calibrationGap": clean(row["calibration_gap"]),
                "auc": clean(row["roc_auc"]),
                "aucLow": clean(row["auc_ci_low"]),
                "aucHigh": clean(row["auc_ci_high"]),
                "brier": clean(row["brier"]),
                "brierLow": clean(row["brier_ci_low"]),
                "brierHigh": clean(row["brier_ci_high"]),
                "reliable": bool(row["auc_reliable"]),
            }
        )
    if sites:
        external["available"] = True
        external["sites"] = sites
        external["rows"] = sites
        values = [site["auc"] for site in sites if site["auc"] is not None]
        external["mean"] = sum(values) / len(values) if values else None
        external["min"] = min(values) if values else None
        external["max"] = max(values) if values else None
        reliable_values = [site["auc"] for site in sites if site["reliable"] and site["auc"] is not None]
        external["meanReliable"] = (
            sum(reliable_values) / len(reliable_values) if reliable_values else None
        )
        pooled = stage4[
            (stage4["experiment"] == "A")
            & (stage4["feature_set"] == "core5")
            & (stage4["model"] == "logreg")
            & (stage4["target"] == "pooled_hd")
        ]
        if not pooled.empty:
            row = pooled.iloc[0]
            external["pooled"] = {
                "label": SITE_LABELS["pooled_hd"],
                "n": int(row["n"]),
                "auc": clean(row["roc_auc"]),
                "aucLow": clean(row["auc_ci_low"]),
                "aucHigh": clean(row["auc_ci_high"]),
                "observedRate": clean(row["observed_rate"]),
                "meanPredicted": clean(row["mean_predicted"]),
                "reliable": bool(row["auc_reliable"]),
            }

if shared_dir is not None:
    shared["available"] = True
    site_ids = ["zas", "cleveland", "hungarian", "switzerland", "va"]
    shared["sites"] = [
        {"id": site, "label": SITE_LABELS[site]} for site in site_ids
    ]
    feature_ids = ["age", "sex", "sbp", "high_fbs", "typical_cp"]
    shared["features"] = [
        {
            "id": feature,
            "label": SHARED_LABELS.get(feature, feature),
        }
        for feature in feature_ids
    ]
    shared_rows = []
    for row in shared_dir.to_dict(orient="records"):
        shared_rows.append(
            {
                "site": clean(row["site"]),
                "siteLabel": SITE_LABELS.get(row["site"], row["site"]),
                "feature": clean(row["feature"]),
                "featureLabel": SHARED_LABELS.get(row["feature"], row["feature_label"]),
                "auc": clean(row["auc"]),
                "direction": clean(row["direction"]),
                "n": int(row["n"]),
                "nHigh": clean(row["n_high"]),
                "rateHigh": clean(row["rate_high"]),
                "nLow": clean(row["n_low"]),
                "rateLow": clean(row["rate_low"]),
                "rateDifference": clean(row["rate_difference"]),
                "diseaseRate": clean(row["disease_rate"]),
                "reliable": bool(row["reliable"]),
                "note": clean(row["note"]),
                "oppositeToZas": bool(row["opposite_to_zas"]),
            }
        )
    shared["rows"] = shared_rows
    shared["chestPain"] = [row for row in shared_rows if row["feature"] == "typical_cp"]
    zas_cp = next((row for row in shared_rows if row["feature"] == "typical_cp" and row["site"] == "zas"), None)
    hd_cp = [row for row in shared_rows if row["feature"] == "typical_cp" and row["site"] != "zas"]
    if zas_cp is not None and hd_cp:
        shared["chestPainPrevalence"] = {
            "zasHigh": zas_cp["nHigh"],
            "zasN": zas_cp["n"],
            "zasRate": zas_cp["nHigh"] / zas_cp["n"] if zas_cp["n"] else None,
            "hdHigh": sum(row["nHigh"] for row in hd_cp),
            "hdN": sum(row["n"] for row in hd_cp),
            "hdRate": sum(row["nHigh"] for row in hd_cp) / sum(row["n"] for row in hd_cp),
        }

# ---------------------------------------------------------- recalibration ----
stage4r = read_csv("stage4_recalibration.csv")
recalibration = {"available": False, "sites": [], "rows": []}
if stage4r is not None and external["available"]:
    subset = stage4r[
        (stage4r["experiment"] == "A")
        & (stage4r["feature_set"] == "core5")
        & (stage4r["model"] == "logreg")
    ]
    if not subset.empty:
        recalibration["available"] = True
        recal_rows = []
        for site in external["sites"]:
            target = subset[subset["target"] == site["site"]]
            if target.empty:
                continue
            by_metric = {
                row["metric"]: row for row in target.to_dict(orient="records")
            }
            predicted = by_metric.get("mean_predicted")
            brier = by_metric.get("brier")
            if predicted is None:
                continue
            recal_rows.append(
                {
                    "site": site["site"],
                    "label": site["label"],
                    "n": site["n"],
                    "nEvents": site["nEvents"],
                    "nNormals": site["nNormals"],
                    "observed": site["observedRate"],
                    "before": clean(predicted["before_mean"]),
                    "beforeLow": clean(predicted["before_low"]),
                    "beforeHigh": clean(predicted["before_high"]),
                    "after": clean(predicted["after_mean"]),
                    "afterLow": clean(predicted["after_low"]),
                    "afterHigh": clean(predicted["after_high"]),
                    "brierBefore": clean(brier["before_mean"]) if brier else None,
                    "brierBeforeLow": clean(brier["before_low"]) if brier else None,
                    "brierBeforeHigh": clean(brier["before_high"]) if brier else None,
                    "brierAfter": clean(brier["after_mean"]) if brier else None,
                    "brierAfterLow": clean(brier["after_low"]) if brier else None,
                    "brierAfterHigh": clean(brier["after_high"]) if brier else None,
                    "reliable": site["reliable"],
                }
            )
        recalibration["sites"] = recal_rows
        recalibration["rows"] = recal_rows

# ------------------------------------------------------------------ tiers ----
tiers_path = ROOT / "configs" / "tiers.yaml"
tiers = {"available": False, "cutoffs": None, "rows": [], "nPatients": None}
if tiers_path.exists():
    tier_data = yaml.safe_load(tiers_path.read_text(encoding="utf-8"))
    tiers["available"] = True
    tiers["cutoffs"] = {
        "low": clean(tier_data.get("low_cutoff")),
        "high": clean(tier_data.get("high_cutoff")),
        "lowRuleMax": clean(tier_data.get("low_rule_max_rate")),
        "highRuleMin": clean(tier_data.get("high_rule_min_rate")),
        "lowRuleMet": bool(tier_data.get("low_rule_met")),
        "highRuleMet": bool(tier_data.get("high_rule_met")),
        "monotonic": bool(tier_data.get("monotonic")),
    }
    tiers["nPatients"] = int(tier_data["n_patients"])
    tiers["rows"] = [
        {
            "id": "low",
            "label": "Low",
            "cutoff": f"≤ {tier_data['low_cutoff']:.3f}",
            "n": int(tier_data["low_n"]),
            "rate": clean(tier_data["low_rate"]),
        },
        {
            "id": "moderate",
            "label": "Moderate",
            "cutoff": f"{tier_data['low_cutoff']:.3f} – {tier_data['high_cutoff']:.3f}",
            "n": int(tier_data["moderate_n"]),
            "rate": clean(tier_data["moderate_rate"]),
        },
        {
            "id": "high",
            "label": "High",
            "cutoff": f"> {tier_data['high_cutoff']:.3f}",
            "n": int(tier_data["high_n"]),
            "rate": clean(tier_data["high_rate"]),
        },
    ]

# -------------------------------------------------------------- conformal ----
stage5c = read_csv("stage5_conformal.csv")
conformal = {"available": False, "overall": None, "ageBands": [], "sex": [], "alpha": None, "target": None}
if stage5c is not None:
    overall = stage5c[stage5c["subgroup_type"] == "overall"]
    if not overall.empty:
        row = overall.iloc[0]

        def conformal_row(item):
            return {
                "subgroup": clean(item["subgroup"]),
                "nPatients": int(item["n_patients"]),
                "nPredictions": int(item["n_predictions"]),
                "coverage": clean(item["coverage"]),
                "coverageLow": clean(item["coverage_ci_low"]),
                "coverageHigh": clean(item["coverage_ci_high"]),
                "uncertain": clean(item["uncertain_share"]),
                "uncertainLow": clean(item["uncertain_ci_low"]),
                "uncertainHigh": clean(item["uncertain_ci_high"]),
                "accuracyNotFlagged": clean(item["accuracy_not_flagged"]),
                "accuracyNotFlaggedLow": clean(item["accuracy_not_flagged_ci_low"]),
                "accuracyNotFlaggedHigh": clean(item["accuracy_not_flagged_ci_high"]),
                "accuracyAll": clean(item["accuracy_all"]),
                "accuracyAllLow": clean(item["accuracy_all_ci_low"]),
                "accuracyAllHigh": clean(item["accuracy_all_ci_high"]),
                "accuracyBase": clean(item["accuracy_all_base_threshold"]),
                "accuracyBaseLow": clean(item["accuracy_all_base_ci_low"]),
                "accuracyBaseHigh": clean(item["accuracy_all_base_ci_high"]),
                "nUncertainPredictions": int(item["n_uncertain_predictions"]),
                "sharePatientsAnyUncertain": clean(item["share_patients_any_uncertain"]),
            }

        conformal["available"] = True
        conformal["alpha"] = clean(row["alpha"])
        conformal["target"] = 1.0 - float(row["alpha"])
        conformal["overall"] = conformal_row(row)
        conformal["ageBands"] = [
            conformal_row(item)
            for item in stage5c[stage5c["subgroup_type"] == "age_band"].to_dict(orient="records")
        ]
        conformal["sex"] = [
            conformal_row(item)
            for item in stage5c[stage5c["subgroup_type"] == "sex"].to_dict(orient="records")
        ]

# --------------------------------------------------------------- patients ----
stage5 = read_csv("stage5_oof.csv")
patients = {"available": False, "rows": [], "n": 0, "repeats": 0}
if stage5 is not None and tiers["available"] and conformal["available"]:
    grouped = []
    for row_id, group in stage5.groupby("row_id", sort=True):
        mean_p = float(group["p_calibrated"].mean())
        if mean_p <= tiers["cutoffs"]["low"]:
            tier = "low"
        elif mean_p <= tiers["cutoffs"]["high"]:
            tier = "moderate"
        else:
            tier = "high"
        repeats = []
        for item in group.sort_values("repeat").to_dict(orient="records"):
            repeats.append(
                {
                    "repeat": int(item["repeat"]),
                    "p": clean(item["p_calibrated"]),
                    "set": clean(item["prediction_set"]),
                }
            )
        grouped.append(
            {
                "id": int(row_id),
                "ageBand": clean(group.iloc[0]["age_band"]),
                "truth": int(group.iloc[0]["y_true"]),
                "meanP": mean_p,
                "tier": tier,
                "repeats": repeats,
            }
        )
    patients["available"] = bool(grouped)
    patients["rows"] = grouped
    patients["n"] = len(grouped)
    patients["repeats"] = int(stage5["repeat"].nunique())

# ------------------------------------------------------------------- SHAP ----
shap_stability = read_csv("stage5b_shap_stability.csv")
shap_domain = read_csv("stage5b_domain_share.csv")
shap = {"available": False, "models": [], "stability": [], "domains": []}
if shap_stability is not None and shap_domain is not None:
    models = []
    for model in ["logreg", "random_forest"]:
        subset = shap_stability[shap_stability["model"] == model]
        if subset.empty:
            continue
        first = subset.iloc[0]
        models.append(
            {
                "id": model,
                "label": "LogReg" if model == "logreg" else "Random forest",
                "scale": clean(first["shap_scale"]),
                "crossModelSpearman": clean(first["cross_model_spearman"]),
                "crossModelJaccard": clean(first["cross_model_top10_jaccard"]),
                "pairwiseSpearmanMean": clean(first["pairwise_spearman_mean"]),
                "pairwiseSpearmanMin": clean(first["pairwise_spearman_min"]),
                "pairwiseSpearmanMax": clean(first["pairwise_spearman_max"]),
                "top10JaccardMean": clean(first["top10_jaccard_mean"]),
            }
        )
    shap["available"] = bool(models)
    shap["models"] = models
    shap["stability"] = rows(
        shap_stability,
        [
            "model",
            "model_label",
            "feature",
            "domain",
            "domain_label",
            "mean_abs_shap",
            "ci_low",
            "ci_high",
            "fold_min",
            "fold_max",
            "mean_rank",
            "rank_overall",
            "top10_count",
            "top10_frequency",
            "n_folds",
            "shap_scale",
        ],
    )
    shap["domains"] = rows(
        shap_domain,
        [
            "model",
            "model_label",
            "domain",
            "domain_label",
            "n_features",
            "mean_share",
            "ci_low",
            "ci_high",
            "fold_min",
            "fold_max",
            "n_folds",
        ],
    )

# ---------------------------------------------------------- reproducibility --
versions_path = REPORTS / "versions.txt"
repro = {"available": False, "seed": None, "capturedAt": None, "python": None, "platform": None, "packages": [], "files": []}
if versions_path.exists():
    text = versions_path.read_text(encoding="utf-8")
    repro["available"] = True
    seed_match = re.search(r"random_seed:\s*(\d+)", text)
    captured_match = re.search(r"captured_at:\s*(\S+)", text)
    python_match = re.search(r"python:\s*(.+)", text)
    platform_match = re.search(r"platform:\s*(.+)", text)
    repro["seed"] = int(seed_match.group(1)) if seed_match else None
    repro["capturedAt"] = captured_match.group(1) if captured_match else None
    raw_python = python_match.group(1).strip() if python_match else None
    version_match = re.match(r"(\d+(?:\.\d+)+)", raw_python or "")
    repro["python"] = version_match.group(1) if version_match else raw_python
    repro["platform"] = platform_match.group(1).strip() if platform_match else None
    in_packages = False
    in_files = False
    for line in text.splitlines():
        if line.startswith("packages:"):
            in_packages, in_files = True, False
            continue
        if line.startswith("data files"):
            in_packages, in_files = False, True
            continue
        match = re.match(r"^\s{2}([A-Za-z0-9_.-]+):\s*(.+)$", line)
        if in_packages and match:
            repro["packages"].append({"name": match.group(1), "version": match.group(2).strip()})
        file_match = re.match(r"^\s{2}(.+?):\s*sha256=([0-9a-f]+)\s+bytes=(\d+)\s+shape=(\S+)", line)
        if in_files and file_match:
            repro["files"].append(
                {
                    "path": file_match.group(1).strip(),
                    "sha256": file_match.group(2),
                    "bytes": int(file_match.group(3)),
                    "shape": file_match.group(4),
                }
            )

# ------------------------------------------------------------- hero + meta ---
hero = {"available": False, "baseline": None, "inflation": None, "external": None}
if s2 is not None:
    subset = s2[
        (s2["feature_set"] == "D_all")
        & (s2["model"] == "logreg")
        & (s2["metric"] == "roc_auc")
    ]
    if not subset.empty:
        row = subset.iloc[0]
        hero["baseline"] = {
            "value": clean(row["value"]),
            "low": clean(row["ci_low"]),
            "high": clean(row["ci_high"]),
            "model": "LogReg",
            "featureSet": "D",
            "nFeatures": int(row["n_features"]),
        }
if stage3i is not None:
    subset = stage3i[
        (stage3i["wrong_variant"] == "WRONG_SMOTE_FIRST")
        & (stage3i["metric"] == "roc_auc")
    ]
    if not subset.empty:
        values = subset["inflation"].astype(float).tolist()
        hero["inflation"] = {
            "mean": sum(values) / len(values),
            "min": min(values),
            "max": max(values),
        }
if external["available"]:
    hero["external"] = {
        "mean": external["mean"],
        "min": external["min"],
        "max": external["max"],
        "nSites": len(external["sites"]),
        "meanReliable": external["meanReliable"],
    }
hero["available"] = bool(hero["baseline"] and hero["inflation"] and hero["external"])

# Dataset counts. Stage 4 target rows carry the authoritative n / event counts.
cohorts = {"available": False}
if stage4 is not None:
    zas_rows = stage4[stage4["target"] == "zas"]
    hd_rows = stage4[stage4["target"] == "pooled_hd"]
    if not zas_rows.empty and not hd_rows.empty:
        zas = zas_rows.iloc[0]
        hd = hd_rows.iloc[0]
        sites = []
        for site in ["cleveland", "hungarian", "switzerland", "va"]:
            subset = stage4[stage4["target"] == site]
            if subset.empty:
                continue
            row = subset.iloc[0]
            sites.append(
                {
                    "id": site,
                    "label": SITE_LABELS[site],
                    "n": int(row["n"]),
                    "nEvents": int(row["n_events"]),
                    "nNormals": int(row["n_normals"]),
                    "rate": clean(row["observed_rate"]),
                    "reliable": bool(row["auc_reliable"]),
                }
            )
        cohorts = {
            "available": True,
            "zas": {
                "label": "ZAS",
                "uci": "UCI 411",
                "n": int(zas["n"]),
                "nEvents": int(zas["n_events"]),
                "nNormals": int(zas["n_normals"]),
                "rate": clean(zas["observed_rate"]),
                "features": int(s2[s2["feature_set"] == "D_all"]["n_features"].iloc[0]) if s2 is not None else None,
                "leakColumns": LEAK_COLUMNS,
            },
            "hd": {
                "label": "Heart Disease",
                "uci": "UCI 45",
                "n": int(hd["n"]),
                "nEvents": int(hd["n_events"]),
                "nNormals": int(hd["n_normals"]),
                "rate": clean(hd["observed_rate"]),
                "sites": sites,
            },
            "balance": {
                "zasRatio": float(zas["n_events"]) / float(zas["n_normals"]),
                "hdRatio": float(hd["n_events"]) / float(hd["n_normals"]),
            },
        }

protocol = {
    "outerFolds": 5,
    "repeats": int(stage5["repeat"].nunique()) if stage5 is not None else None,
    "innerFolds": 3,
    "bootstrap": 1000,
    "rfTrees": 150,
    "threshold": 0.5,
    "narrowingPercent": 50,
    "seed": repro["seed"],
    "alpha": conformal["alpha"],
    "recalibrationRepeats": int(stage4r["valid_repeats"].max()) if stage4r is not None else None,
    "recalibrationFraction": 0.2,
    "nFoldsStability": int(shap_stability["n_folds"].max()) if shap_stability is not None else None,
}

meta = {
    "title": "CARP · leakage-safe CAD risk prediction",
    "repo": "https://github.com/Aryan-Swarnkar/SIP-project",
    "disclaimer": "Research demo for a student project. Not medical advice and not a diagnostic tool.",
    "credit": "Design process: unslop by Damir Sokolovsky (@heydamir), CC BY 4.0",
    "authors": [
        {"name": "Priyanshi Nagariya", "role": "AI&DS, 2nd year, MITS Gwalior"},
        {"name": "Aryan Swarnkar", "role": "AI&DS, 2nd year, MITS Gwalior"},
    ],
    "mentor": "Dr. Sanjay Dhanka",
    "sourceNote": "Every result on this page is generated from reports/ by site/build_data.py.",
    "citations": [
        {
            "label": "Z-Alizadeh Sani et al. (2017). Z-Alizadeh Sani CAD dataset. UCI Machine Learning Repository, ID 411.",
            "url": "https://doi.org/10.24432/C5T30C",
        },
        {
            "label": "Detrano et al. (1989). Heart Disease dataset. UCI Machine Learning Repository, ID 45.",
            "url": "https://doi.org/10.24432/C52P4X",
        },
        {
            "label": "Pedregosa et al. (2011). Scikit-learn: machine learning in Python. JMLR 12, 2825–2830.",
            "url": "https://scikit-learn.org",
        },
        {
            "label": "Lundberg & Lee (2017). A unified approach to interpreting model predictions. NeurIPS 30.",
            "url": "https://arxiv.org/abs/1705.07874",
        },
        {
            "label": "Angelopoulos & Bates (2023). Conformal prediction: a gentle introduction.",
            "url": "https://arxiv.org/abs/2107.07511",
        },
    ],
}

availability = {
    "hero": hero["available"],
    "baseline": baseline["available"],
    "ablation": ablation["available"],
    "leakage": leakage["available"],
    "external": external["available"],
    "shared": shared["available"],
    "recalibration": recalibration["available"],
    "tiers": tiers["available"],
    "conformal": conformal["available"],
    "patients": patients["available"],
    "shap": shap["available"],
    "repro": repro["available"],
    "cohorts": cohorts["available"],
}

payload = {
    "meta": meta,
    "protocol": protocol,
    "hero": hero,
    "cohorts": cohorts,
    "baseline": baseline,
    "ablation": ablation,
    "leakage": leakage,
    "external": external,
    "shared": shared,
    "recalibration": recalibration,
    "tiers": tiers,
    "conformal": conformal,
    "patients": patients,
    "shap": shap,
    "repro": repro,
    "availability": availability,
}

# Remove records whose required values are all absent, but keep flags stable.
encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
out = SITE / "data.js"
out.write_text(
    "/* Generated by site/build_data.py from reports/. Do not edit by hand. */\n"
    "window.DATA = " + encoded + ";\n",
    encoding="utf-8",
)
print(f"wrote {out} ({out.stat().st_size:,} bytes)")
print("available:", ", ".join(key for key, value in availability.items() if value))
print("missing:", ", ".join(key for key, value in availability.items() if not value) or "none")
