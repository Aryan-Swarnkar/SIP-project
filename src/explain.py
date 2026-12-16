"""Stage 6a: per-patient explanations for the ZAS set-D LogReg model."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.stage6_common import (
    DOMAIN_LABELS,
    DOMAIN_ORDER,
    FIGURES,
    REPORTS,
    SITE,
    check_data_hashes,
    ensure_dirs,
    feature_groups,
    json_dump,
    load_zas,
    print_summary,
    print_table,
    set_d_columns,
    write_csv,
)

EXPLANATIONS_PATH = REPORTS / "patient_explanations.csv"
FACTORS_PATH = REPORTS / "patient_explanation_factors.csv"
SITE_JSON_PATH = SITE / "patient_explanations.json"

FEATURE_LABELS = {
    "Age": "age",
    "Weight": "weight",
    "Length": "height",
    "Sex": "sex",
    "BMI": "BMI",
    "DM": "diabetes",
    "HTN": "hypertension",
    "Current Smoker": "current smoker",
    "EX-Smoker": "ex-smoker",
    "FH": "family history",
    "Obesity": "obesity",
    "CRF": "renal failure",
    "CVA": "stroke history",
    "Airway disease": "airway disease",
    "Thyroid Disease": "thyroid disease",
    "CHF": "heart failure",
    "DLP": "dyslipidaemia",
    "BP": "systolic BP",
    "PR": "pulse rate",
    "Edema": "edema",
    "Weak Peripheral Pulse": "weak peripheral pulse",
    "Lung rales": "lung rales",
    "Systolic Murmur": "systolic murmur",
    "Diastolic Murmur": "diastolic murmur",
    "Typical Chest Pain": "typical chest pain",
    "Dyspnea": "dyspnea",
    "Function Class": "function class",
    "Atypical": "atypical chest pain",
    "Nonanginal": "non-anginal pain",
    "LowTH Ang": "low-threshold angina",
    "Q Wave": "Q wave",
    "St Elevation": "ST elevation",
    "St Depression": "ST depression",
    "Tinversion": "T inversion",
    "LVH": "LV hypertrophy",
    "Poor R Progression": "poor R progression",
    "BBB": "bundle branch block",
    "FBS": "fasting blood sugar",
    "CR": "creatinine",
    "TG": "triglycerides",
    "LDL": "LDL",
    "HDL": "HDL",
    "BUN": "BUN",
    "ESR": "ESR",
    "HB": "haemoglobin",
    "K": "potassium",
    "Na": "sodium",
    "WBC": "white cell count",
    "Lymph": "lymphocytes",
    "Neut": "neutrophils",
    "PLT": "platelets",
    "EF-TTE": "EF-TTE",
    "Region RWMA": "region RWMA",
    "VHD": "valve disease",
}

UNITS = {
    "Age": "years",
    "Weight": "kg",
    "Length": "cm",
    "BMI": "kg/m2",
    "BP": "mmHg",
    "PR": "bpm",
    "FBS": "mg/dL",
    "CR": "mg/dL",
    "TG": "mg/dL",
    "LDL": "mg/dL",
    "HDL": "mg/dL",
    "BUN": "mg/dL",
    "ESR": "mm/h",
    "HB": "g/dL",
    "K": "mEq/L",
    "Na": "mEq/L",
    "WBC": "cells/uL",
    "Lymph": "%",
    "Neut": "%",
    "PLT": "cells/uL",
    "EF-TTE": "%",
}

BINARY_YES_NO = {
    "Y": "yes",
    "N": "no",
    "1": "yes",
    "0": "no",
    "1.0": "yes",
    "0.0": "no",
    "M": "male",
    "F": "female",
    "Male": "male",
    "Female": "female",
    "Fmale": "female (source typo Fmale)",
}


def display_value(feature: str, value) -> str:
    if pd.isna(value):
        return "missing"
    if isinstance(value, str):
        return BINARY_YES_NO.get(value, value)
    number = float(value)
    if feature in UNITS:
        if abs(number - round(number)) < 1e-9:
            return f"{int(round(number))} {UNITS[feature]}"
        return f"{number:.1f} {UNITS[feature]}"
    if abs(number - round(number)) < 1e-9:
        return str(int(round(number)))
    return f"{number:.3g}"


def load_inputs():
    X, y, raw = load_zas()
    explanations_path = REPORTS / "stage6_shap_values.csv"
    folds_path = REPORTS / "stage6_shap_folds.csv"
    if not explanations_path.exists() or not folds_path.exists():
        from src.shap_cache import build_cache

        build_cache()
    shap_values = pd.read_csv(explanations_path)
    for column in ("row_id", "repeat", "fold"):
        shap_values[column] = shap_values[column].astype(int)
    oof = pd.read_csv(REPORTS / "stage5_oof.csv")
    import yaml

    tiers = yaml.safe_load((Path("configs") / "tiers.yaml").read_text(encoding="utf-8"))
    groups = feature_groups()
    return X, y, raw, shap_values, oof, tiers, groups


def domain_sum(row: pd.Series, features: list[str], groups: dict) -> dict[str, float]:
    result = {}
    for domain in DOMAIN_ORDER:
        columns = [feature for feature in groups[domain] if feature in features]
        result[domain] = float(row[columns].sum())
    return result


def format_factor(feature: str, value, shap_value: float, domain: str) -> dict:
    return {
        "feature": feature,
        "label": FEATURE_LABELS.get(feature, feature),
        "value": None if pd.isna(value) else value.item() if hasattr(value, "item") else value,
        "value_display": display_value(feature, value),
        "shap": float(shap_value),
        "domain": domain,
        "domain_label": DOMAIN_LABELS[domain],
    }


def build_patient_records() -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    X, y, raw, shap_values, oof, tiers, groups = load_inputs()
    features = [column for column in set_d_columns() if column != "Exertional CP"]
    mapping = {feature: domain for domain in DOMAIN_ORDER for feature in groups[domain]}
    missing = sorted(set(features) - set(mapping))
    if missing:
        raise RuntimeError(f"features missing a domain: {missing}")

    logreg = shap_values[shap_values["model"] == "logreg"].copy()
    if logreg.empty:
        raise RuntimeError("no LogReg SHAP values in cache")
    repeat0 = logreg[logreg["repeat"] == 0].copy()
    if repeat0["row_id"].nunique() != len(X):
        raise RuntimeError("repeat-0 SHAP does not cover every patient")

    oof0 = oof[oof["repeat"] == 0].set_index("row_id")
    mean_p = oof.groupby("row_id")["p_calibrated"].mean()
    intervals = None
    interval_path = REPORTS / "stage6e_intervals.csv"
    if interval_path.exists():
        intervals = pd.read_csv(interval_path).set_index("row_id")

    wide_rows: list[dict] = []
    factor_rows: list[dict] = []
    json_patients: list[dict] = []

    for row_id in range(len(X)):
        shap_row = repeat0[repeat0["row_id"] == row_id].iloc[0]
        oof_row = oof0.loc[row_id]
        patient_mean = float(mean_p.loc[row_id])
        if patient_mean < tiers["low_cutoff"]:
            tier = "Low"
        elif patient_mean >= tiers["high_cutoff"]:
            tier = "High"
        else:
            tier = "Moderate"

        domain_values = domain_sum(shap_row, features, groups)
        factor_records = []
        for feature in features:
            value = X.iloc[row_id][feature]
            factor_records.append(
                {
                    "feature": feature,
                    "value": value,
                    "shap": float(shap_row[feature]),
                    "domain": mapping[feature],
                }
            )
        positive = sorted(
            [item for item in factor_records if item["shap"] > 0],
            key=lambda item: item["shap"],
            reverse=True,
        )[:5]
        negative = sorted(
            [item for item in factor_records if item["shap"] < 0],
            key=lambda item: item["shap"],
        )[:5]

        raising = [
            format_factor(item["feature"], item["value"], item["shap"], item["domain"])
            for item in positive
        ]
        lowering = [
            format_factor(item["feature"], item["value"], item["shap"], item["domain"])
            for item in negative
        ]

        top_domain = max(DOMAIN_ORDER, key=lambda domain: abs(domain_values[domain]))
        low_domain = min(DOMAIN_ORDER, key=lambda domain: abs(domain_values[domain]))
        risk = float(oof_row["p_calibrated"])
        risk_pct = round(risk * 100.0, 1)

        if raising:
            raise_text = (
                f"{raising[0]['label']} = {raising[0]['value_display']} "
                f"({raising[0]['shap']:+.2f} log-odds)"
            )
            if len(raising) > 1:
                raise_text += (
                    f" and {raising[1]['label']} = {raising[1]['value_display']} "
                    f"({raising[1]['shap']:+.2f})"
                )
        else:
            raise_text = "no factor had a positive contribution"
        if lowering:
            lower_text = (
                f"{lowering[0]['label']} = {lowering[0]['value_display']} "
                f"({lowering[0]['shap']:+.2f})"
            )
            if len(lowering) > 1:
                lower_text += (
                    f" and {lowering[1]['label']} = {lowering[1]['value_display']} "
                    f"({lowering[1]['shap']:+.2f})"
                )
        else:
            lower_text = "no factor had a negative contribution"

        sentence = (
            f"Risk {risk_pct:.1f}% ({tier} tier). The strongest contributions toward "
            f"higher risk were {raise_text}; the strongest against higher risk were "
            f"{lower_text}. {DOMAIN_LABELS[top_domain]} had the largest absolute summed "
            f"contribution ({domain_values[top_domain]:+.2f} log-odds) and "
            f"{DOMAIN_LABELS[low_domain]} the smallest absolute summed contribution "
            f"({domain_values[low_domain]:+.2f}). This describes what drives the "
            "model's output, not the cause of disease."
        )

        record = {
            "row_id": row_id,
            "risk_pct": risk_pct,
            "risk": risk,
            "tier": tier,
            "conformal_set": str(oof_row["prediction_set"]),
            "uncertain": bool(oof_row["uncertain"]),
            "age_band": str(oof_row["age_band"]),
            "y_true": int(y.iloc[row_id]),
            "base_value": float(shap_row["base_value"]),
            "sentence": sentence,
        }
        if intervals is not None and row_id in intervals.index:
            interval_row = intervals.loc[row_id]
            record.update(
                {
                    "interval_low": float(interval_row["interval_low"]),
                    "interval_high": float(interval_row["interval_high"]),
                    "interval_width": float(interval_row["interval_width"]),
                    "interval_width_mean": float(interval_row["interval_width_mean"]),
                }
            )
        for direction, items in (("raising", raising), ("lowering", lowering)):
            for rank, item in enumerate(items, 1):
                factor_rows.append(
                    {
                        "row_id": row_id,
                        "direction": direction,
                        "rank": rank,
                        "feature": item["feature"],
                        "domain": item["domain"],
                        "value": item["value"],
                        "value_display": item["value_display"],
                        "shap": item["shap"],
                    }
                )
        for domain in DOMAIN_ORDER:
            record[f"shap_{domain}"] = domain_values[domain]
        record["top_domain"] = top_domain
        record["top_domain_label"] = DOMAIN_LABELS[top_domain]
        wide_rows.append(record)
        json_patients.append(
            {
                **record,
                "raising": raising,
                "lowering": lowering,
                "domain_contributions": domain_values,
                "domain_contributions_label": {
                    DOMAIN_LABELS[key]: value for key, value in domain_values.items()
                },
            }
        )

    wide = pd.DataFrame(wide_rows).sort_values("row_id", ignore_index=True)
    factors = pd.DataFrame(factor_rows).sort_values(
        ["row_id", "direction", "rank"], ignore_index=True
    )
    return wide, factors, json_patients


def plot_beeswarm(X: pd.DataFrame, values: pd.DataFrame, model: str, path: Path) -> None:
    import shap

    subset = values[(values["model"] == model) & (values["repeat"] == 0)].copy()
    features = [column for column in set_d_columns() if column != "Exertional CP"]
    subset = subset.sort_values("row_id").reset_index(drop=True)
    if len(subset) != len(X):
        raise RuntimeError(f"{model}: beeswarm has {len(subset)} rows, expected {len(X)}")
    data = X[features].copy()
    for column in data.columns:
        if data[column].dtype == object or str(data[column].dtype).startswith("str"):
            categories = {value: index for index, value in enumerate(sorted(data[column].dropna().unique()))}
            data[column] = data[column].map(categories)
    plt.figure(figsize=(9.5, 6.6))
    shap.summary_plot(
        subset[features].to_numpy(),
        data[features].to_numpy(),
        feature_names=[FEATURE_LABELS.get(feature, feature) for feature in features],
        max_display=15,
        show=False,
    )
    plt.title(
        f"{'LogReg' if model == 'logreg' else 'RandomForest'} SHAP, repeat 0 "
        "(colour = original feature value; categories coded ordinally)",
        fontsize=10,
        loc="left",
    )
    plt.xlabel("SHAP value (log-odds for LogReg, probability for RandomForest)")
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()


def plot_waterfall(
    X: pd.DataFrame,
    values: pd.DataFrame,
    row_id: int,
    title: str,
    path: Path,
) -> None:
    import shap

    features = [column for column in set_d_columns() if column != "Exertional CP"]
    subset = values[
        (values["model"] == "logreg")
        & (values["repeat"] == 0)
        & (values["row_id"] == row_id)
    ]
    if subset.empty:
        raise RuntimeError(f"no repeat-0 LogReg SHAP for row {row_id}")
    row = subset.iloc[0]
    display = [display_value(feature, X.iloc[row_id][feature]) for feature in features]
    explanation = shap.Explanation(
        values=row[features].to_numpy(dtype=float),
        base_values=float(row["base_value"]),
        data=np.asarray(display, dtype=object),
        feature_names=[FEATURE_LABELS.get(feature, feature) for feature in features],
    )
    plt.figure(figsize=(9.5, 6.4))
    shap.plots.waterfall(explanation, max_display=12, show=False)
    plt.title(title, fontsize=11, loc="left")
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()


def generate_figures(wide: pd.DataFrame) -> None:
    X, _, _, shap_values, _, _, _ = load_inputs()
    plot_beeswarm(X, shap_values, "logreg", FIGURES / "shap_beeswarm_logreg.png")
    plot_beeswarm(X, shap_values, "random_forest", FIGURES / "shap_beeswarm_rf.png")

    low_row = int(wide[wide["tier"] == "Low"].sort_values("risk").iloc[0]["row_id"])
    high_row = int(wide[wide["tier"] == "High"].sort_values("risk").iloc[-1]["row_id"])
    uncertain = wide[wide["uncertain"]]
    uncertain_row = int(uncertain.sort_values("row_id").iloc[0]["row_id"])
    plot_waterfall(
        X,
        shap_values,
        low_row,
        f"Row {low_row}: Low tier, risk {wide.loc[wide['row_id'] == low_row, 'risk_pct'].iloc[0]:.1f}%",
        FIGURES / "shap_waterfall_low.png",
    )
    plot_waterfall(
        X,
        shap_values,
        high_row,
        f"Row {high_row}: High tier, risk {wide.loc[wide['row_id'] == high_row, 'risk_pct'].iloc[0]:.1f}%",
        FIGURES / "shap_waterfall_high.png",
    )
    plot_waterfall(
        X,
        shap_values,
        uncertain_row,
        f"Row {uncertain_row}: uncertain conformal set, risk {wide.loc[wide['row_id'] == uncertain_row, 'risk_pct'].iloc[0]:.1f}%",
        FIGURES / "shap_waterfall_uncertain.png",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-figures", action="store_true")
    args = parser.parse_args()
    ensure_dirs()
    check_data_hashes()
    wide, factors, patients = build_patient_records()
    write_csv(wide, EXPLANATIONS_PATH)
    write_csv(factors, FACTORS_PATH)
    json_dump(
        {
            "available": True,
            "model": "LogReg",
            "feature_set": "D_all",
            "repeat": 0,
            "shap_scale": "log-odds",
            "n_patients": len(wide),
            "note": "Explanations describe what the model uses, not what causes disease.",
            "patients": patients,
        },
        SITE_JSON_PATH,
    )
    print(f"[saved] {EXPLANATIONS_PATH.relative_to(REPORTS.parent)} ({len(wide)} rows)")
    print(f"[saved] {FACTORS_PATH.relative_to(REPORTS.parent)} ({len(factors)} rows)")
    print(f"[saved] {SITE_JSON_PATH.relative_to(REPORTS.parent)}")

    table = wide[
        ["row_id", "risk_pct", "tier", "conformal_set", "uncertain", "top_domain_label"]
    ].head(10)
    print_table("First 10 patient explanations", table)
    counts = wide["tier"].value_counts().reindex(["Low", "Moderate", "High"]).fillna(0).astype(int)
    uncertain_share = wide["uncertain"].mean()
    mean_risk = wide["risk"].mean()
    top_raise = factors[factors["direction"] == "raising"].groupby("feature").size().sort_values(ascending=False)
    top_lower = factors[factors["direction"] == "lowering"].groupby("feature").size().sort_values(ascending=False)
    print_summary(
        [
            f"Explained all {len(wide)} patients with repeat-0 LogReg SHAP; risk and conformal set use the same repeat, while the tier uses the five-repeat mean.",
            f"Tier counts are Low {counts['Low']}, Moderate {counts['Moderate']}, High {counts['High']}; mean calibrated risk is {mean_risk:.3f}.",
            f"{uncertain_share:.1%} of repeat-0 patients have an uncertain conformal set; the explanations do not change that uncertainty.",
            f"The most frequent raising features are {', '.join(top_raise.head(3).index)}; the most frequent lowering features are {', '.join(top_lower.head(3).index)}.",
            "Every sentence describes the model's output, not a cause of disease; no clinical action is implied.",
        ]
    )
    if not args.skip_figures:
        generate_figures(wide)
        print(f"[saved] figures in {FIGURES.relative_to(REPORTS.parent)}")


if __name__ == "__main__":
    main()
