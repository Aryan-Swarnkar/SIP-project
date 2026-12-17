"""Fit the final demo LogReg, export pure-arithmetic parameters, check parity."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from src.cv import INNER_SPLITS, PARAM_GRIDS, SEED, build_pipeline
from src.stage6_common import (
    ALPHA,
    CONFIGS,
    MODELS,
    REPORTS,
    SITE,
    check_data_hashes,
    conformal_qhat,
    conformal_set,
    ensure_dirs,
    feature_groups,
    json_dump,
    load_zas,
    select_tier_pair,
    set_d_columns,
    write_csv,
)

PARAMS_PATH = SITE / "model_params.json"
PARAMS_JS_PATH = SITE / "model_params.js"
TIERS_API_PATH = CONFIGS / "tiers_api.yaml"
MODEL_PATH = MODELS / "final_logreg.joblib"
PARITY_PATH = REPORTS / "final_model_checks.csv"
PATIENTS_PATH = REPORTS / "final_model_patients.json"
DEMO_PATIENTS_PATH = SITE / "demo_patients.js"

# Raw-data quirks applied inside every pipeline; the exported scorers must
# reproduce them or raw `Fmale` rows will silently fall back to the mode.
VALUE_FIXES = {"Sex": {"Fmale": "Female"}}

FEATURE_LABELS = {
    "Age": "age",    "Weight": "weight",
    "Length": "height",
    "BMI": "BMI",
    "DM": "diabetes",
    "HTN": "hypertension",
    "Current Smoker": "current smoker",
    "EX-Smoker": "ex-smoker",
    "FH": "family history",
    "BP": "systolic BP",
    "PR": "pulse rate",
    "Edema": "edema",
    "Typical Chest Pain": "typical chest pain",
    "Function Class": "function class",
    "Q Wave": "Q wave",
    "St Elevation": "ST elevation",
    "St Depression": "ST depression",
    "Tinversion": "T inversion",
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
    "Sex": "sex",
    "Obesity": "obesity",
    "CRF": "renal failure",
    "CVA": "stroke history",
    "Airway disease": "airway disease",
    "Thyroid Disease": "thyroid disease",
    "CHF": "heart failure",
    "DLP": "dyslipidaemia",
    "Weak Peripheral Pulse": "weak peripheral pulse",
    "Lung rales": "lung rales",
    "Systolic Murmur": "systolic murmur",
    "Diastolic Murmur": "diastolic murmur",
    "Dyspnea": "dyspnea",
    "Atypical": "atypical chest pain",
    "Nonanginal": "non-anginal pain",
    "LowTH Ang": "low-threshold angina",
    "LVH": "LV hypertrophy",
    "Poor R Progression": "poor R progression",
    "BBB": "bundle branch block",
    "VHD": "valve disease",
    "Exertional CP": "exertional chest pain",
}


def sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exponential = math.exp(value)
    return exponential / (1.0 + exponential)


def isotonic_predict(x: float, xs: list[float], ys: list[float]) -> float:
    if not xs:
        return 0.0
    if len(xs) == 1:
        return float(ys[0])
    if x <= xs[0]:
        return float(ys[0])
    if x >= xs[-1]:
        return float(ys[-1])
    low = 0
    high = len(xs) - 1
    while high - low > 1:
        middle = (low + high) // 2
        if xs[middle] <= x:
            low = middle
        else:
            high = middle
    fraction = (x - xs[low]) / (xs[high] - xs[low])
    return float(ys[low] + fraction * (ys[high] - ys[low]))


def encode_patient(params: dict, patient: dict) -> tuple[float, list[dict]]:
    contributions = []
    logit = float(params["intercept"])
    for item in params["preprocessing"]["numeric"]:
        name = item["name"]
        value = patient.get(name)
        if value is None or (isinstance(value, float) and not math.isfinite(value)):
            value = item["median"]
        value = float(value)
        scaled = (value - item["mean"]) / item["scale"] if item["scale"] else 0.0
        coefficient = params["coefficient_map"].get(name, 0.0)
        contribution = coefficient * scaled
        logit += contribution
        contributions.append({"feature": name, "encoded": name, "contribution": contribution})
    for item in params["preprocessing"]["categorical"]:
        name = item["name"]
        value = patient.get(name)
        if value is None:
            value = item["mode"]
        value = str(value)
        value = params.get("value_fixes", {}).get(name, {}).get(value, value)
        for category in item["categories"]:
            encoded = f"{name}_{category}"
            indicator = 1.0 if value == category else 0.0
            coefficient = params["coefficient_map"].get(encoded, 0.0)
            contribution = coefficient * indicator
            logit += contribution
            contributions.append(
                {"feature": name, "encoded": encoded, "contribution": contribution}
            )
    return logit, contributions


def score_raw(params: dict, patient: dict) -> float:
    logit, _ = encode_patient(params, patient)
    return sigmoid(logit)


def score_calibrated(params: dict, patient: dict) -> float:
    raw = score_raw(params, patient)
    return isotonic_predict(
        raw, params["isotonic"]["x"], params["isotonic"]["y"]
    )


def score_interval(params: dict, patient: dict) -> tuple[float, float]:
    encoded_vector = encoded_patient_vector(params, patient)
    probabilities = []
    for vector in params["bootstrap"]["coefficients"]:
        coefficients = vector[:-1]
        intercept = vector[-1]
        raw = sigmoid(intercept + float(np.dot(coefficients, encoded_vector)))
        probabilities.append(
            isotonic_predict(raw, params["isotonic"]["x"], params["isotonic"]["y"])
        )
    low, high = np.percentile(probabilities, [2.5, 97.5])
    return float(low), float(high)


def patient_contributions(params: dict, patient: dict) -> list[dict]:
    """Linear SHAP-style contributions with the encoded baseline subtracted."""
    baseline = {
        item["name"]: float(item["baseline"]) for item in params["encoded_features"]
    }
    contributions: dict[str, float] = {}
    values: dict[str, object] = {}
    imputed: dict[str, bool] = {}
    for item in params["preprocessing"]["numeric"]:
        name = item["name"]
        raw = patient.get(name)
        missing = raw is None or (isinstance(raw, float) and not math.isfinite(raw))
        value = item["median"] if missing else float(raw)
        scaled = (value - item["mean"]) / item["scale"] if item["scale"] else 0.0
        coefficient = params["coefficient_map"].get(name, 0.0)
        contributions[name] = coefficient * (scaled - baseline.get(name, 0.0))
        values[name] = value
        imputed[name] = missing
    for item in params["preprocessing"]["categorical"]:
        name = item["name"]
        raw = patient.get(name)
        missing = raw is None
        value = item["mode"] if missing else str(raw)
        value = params.get("value_fixes", {}).get(name, {}).get(value, value)
        values[name] = value
        imputed[name] = missing
        total = 0.0
        for category in item["categories"]:
            encoded = f"{name}_{category}"
            indicator = 1.0 if value == category else 0.0
            coefficient = params["coefficient_map"].get(encoded, 0.0)
            total += coefficient * (indicator - baseline.get(encoded, 0.0))
        contributions[name] = total
    rows = []
    for name, contribution in contributions.items():
        rows.append(
            {
                "feature": name,
                "label": params["feature_labels"].get(name, name),
                "value": values[name],
                "imputed": bool(imputed[name]),
                "contribution": float(contribution),
                "domain": params["domain_by_feature"].get(name),
            }
        )
    return rows


def encoded_patient_vector(params: dict, patient: dict) -> list[float]:
    values = []
    for item in params["preprocessing"]["numeric"]:
        name = item["name"]
        value = patient.get(name)
        if value is None or (isinstance(value, float) and not math.isfinite(value)):
            value = item["median"]
        values.append((float(value) - item["mean"]) / item["scale"] if item["scale"] else 0.0)
    for item in params["preprocessing"]["categorical"]:
        name = item["name"]
        value = patient.get(name)
        if value is None:
            value = item["mode"]
        value = str(value)
        value = params.get("value_fixes", {}).get(name, {}).get(value, value)
        values.extend(1.0 if value == category else 0.0 for category in item["categories"])
    return values


def fit_final_search(X: pd.DataFrame, y: pd.Series) -> GridSearchCV:
    """Inner-CV search used by the all-data final model.

    Kept as a named helper so tests can wrap the pipeline in a leak guard and
    prove that a forbidden row entering fit() raises immediately.
    """
    search = GridSearchCV(
        build_pipeline("logreg", X),
        PARAM_GRIDS["logreg"],
        scoring="roc_auc",
        cv=StratifiedKFold(n_splits=INNER_SPLITS, shuffle=True, random_state=SEED),
        refit=True,
        n_jobs=1,
        error_score="raise",
    )
    search.fit(X, y)
    return search


def fit_final_model() -> dict:
    X, y, _ = load_zas()
    search = fit_final_search(X, y)
    best_c = float(search.best_params_["model__C"])
    pipeline = search.best_estimator_
    model = pipeline.named_steps["model"]
    prep = pipeline.named_steps["prep"]
    numeric_pipe = prep.named_transformers_["numeric"]
    categorical_pipe = prep.named_transformers_["categorical"]
    numeric_features = [str(name) for name in prep.transformers_[0][2]]
    categorical_features = [str(name) for name in prep.transformers_[1][2]]
    medians = [float(value) for value in numeric_pipe.named_steps["impute"].statistics_]
    means = [float(value) for value in numeric_pipe.named_steps["scale"].mean_]
    scales = [float(value) for value in numeric_pipe.named_steps["scale"].scale_]
    modes = [str(value) for value in categorical_pipe.named_steps["impute"].statistics_]
    categories = [
        [str(value) for value in category]
        for category in categorical_pipe.named_steps["onehot"].categories_
    ]
    encoded_names = [str(name) for name in prep.get_feature_names_out()]
    coefficients = [float(value) for value in model.coef_[0]]
    intercept = float(model.intercept_[0])

    numeric_block = [
        {
            "name": name,
            "median": medians[index],
            "mean": means[index],
            "scale": scales[index],
        }
        for index, name in enumerate(numeric_features)
    ]
    categorical_block = [
        {
            "name": name,
            "mode": modes[index],
            "categories": categories[index],
        }
        for index, name in enumerate(categorical_features)
    ]

    # Cross-fitted OOF raw probabilities are the honest source for calibration.
    stage5 = pd.read_csv(REPORTS / "stage5_oof.csv")
    oof = (
        stage5.groupby("row_id", as_index=False)
        .agg(y=("y_true", "first"), p=("p_uncalibrated", "mean"))
        .sort_values("row_id")
    )
    isotonic = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    isotonic.fit(oof["p"], oof["y"])
    oof_calibrated = np.clip(isotonic.predict(oof["p"]), 0.0, 1.0)
    scores = np.where(oof["y"].to_numpy(dtype=int) == 1, 1.0 - oof["p"], oof["p"])
    q_hat = conformal_qhat(scores, alpha=ALPHA)
    tier_frame = pd.DataFrame(
        {"row_id": oof["row_id"], "y": oof["y"], "p": oof_calibrated}
    )
    low_cutoff, high_cutoff, selection = select_tier_pair(tier_frame)
    low_mask = tier_frame["p"] < low_cutoff
    high_mask = tier_frame["p"] >= high_cutoff
    moderate_mask = ~(low_mask | high_mask)
    tier_config = {
        "source": "final demo LogReg fit on all 303 ZAS rows",
        "selection": selection,
        "low_rule_max_rate": 0.10,
        "high_rule_min_rate": 0.90,
        "low_cutoff": low_cutoff,
        "high_cutoff": high_cutoff,
        "n_patients": len(tier_frame),
        "low_n": int(low_mask.sum()),
        "moderate_n": int(moderate_mask.sum()),
        "high_n": int(high_mask.sum()),
        "low_rate": float(tier_frame.loc[low_mask, "y"].mean()),
        "moderate_rate": float(tier_frame.loc[moderate_mask, "y"].mean()),
        "high_rate": float(tier_frame.loc[high_mask, "y"].mean()),
        "note": (
            "Cutoffs recomputed on the final model's calibrated OOF risks; "
            "they can differ from configs/tiers.yaml, which came from the fold-local Stage 5a model."
        ),
    }
    TIERS_API_PATH.parent.mkdir(parents=True, exist_ok=True)
    TIERS_API_PATH.write_text(
        yaml.safe_dump(tier_config, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )

    # Bootstrap coefficient uncertainty on the fixed encoded matrix.
    encoded = np.asarray(pipeline[:-1].transform(X), dtype=float)
    rng = np.random.default_rng(SEED)
    bootstrap_vectors = []
    for _ in range(200):
        sample = rng.choice(len(encoded), size=len(encoded), replace=True)
        if len(np.unique(y.to_numpy()[sample])) < 2:
            continue
        fit = LogisticRegression(
            C=best_c,
            l1_ratio=0.0,
            solver="lbfgs",
            max_iter=5000,
            random_state=SEED,
        )
        fit.fit(encoded[sample], y.to_numpy()[sample])
        bootstrap_vectors.append(
            [float(value) for value in fit.coef_[0]] + [float(fit.intercept_[0])]
        )
    if len(bootstrap_vectors) < 190:
        raise RuntimeError(f"only {len(bootstrap_vectors)} bootstrap coefficient vectors")

    bounds = json.loads((CONFIGS / "feature_bounds.json").read_text(encoding="utf-8"))
    groups = feature_groups()
    domain_map = {
        feature: domain for domain in groups for feature in groups[domain]
    }
    encoded_baseline = np.asarray(pipeline[:-1].transform(X), dtype=float).mean(axis=0)
    coefficient_map = {
        name: coefficient for name, coefficient in zip(encoded_names, coefficients)
    }
    stage2 = pd.read_csv(REPORTS / "stage2_results.csv")
    cv_metrics = {}
    for metric in (
        "roc_auc",
        "pr_auc",
        "accuracy",
        "precision",
        "recall",
        "specificity",
        "f1",
        "brier",
    ):
        row = stage2[
            (stage2["feature_set"] == "D_all")
            & (stage2["model"] == "logreg")
            & (stage2["metric"] == metric)
        ].iloc[0]
        cv_metrics[metric] = {
            "value": float(row["value"]),
            "ci_low": float(row["ci_low"]),
            "ci_high": float(row["ci_high"]),
        }
    from sklearn.metrics import roc_auc_score

    oof_auc = float(roc_auc_score(oof["y"].to_numpy(dtype=int), oof_calibrated))
    stage4 = pd.read_csv(REPORTS / "stage4_results.csv")
    external = stage4[
        (stage4["experiment"] == "A")
        & (stage4["feature_set"] == "core5_stt")
        & (stage4["model"] == "logreg")
        & (stage4["target"] == "pooled_hd")
    ].iloc[0]
    sets, _ = conformal_set(oof["p"].to_numpy(dtype=float), q_hat)
    covered = np.array(
        [
            label == "both"
            or (label == "CAD" and true == 1)
            or (label == "Normal" and true == 0)
            for label, true in zip(sets, oof["y"].to_numpy(dtype=int))
        ]
    )
    params = {
        "model": "LogReg",
        "feature_set": "D_all",
        "seed": SEED,
        "n_train": int(len(X)),
        "best_c": best_c,
        "cv_metrics": cv_metrics,
        "oof_auc_calibrated": oof_auc,
        "external_core5_stt_auc": {
            "value": float(external["roc_auc"]),
            "ci_low": float(external["auc_ci_low"]),
            "ci_high": float(external["auc_ci_high"]),
            "note": "ZAS-trained shared core5+STT LogReg on pooled HD, Stage 4 experiment A",
        },
        "oof_conformal_coverage": float(covered.mean()),
        "preprocessing": {
            "numeric": numeric_block,
            "categorical": categorical_block,
        },
        "value_fixes": VALUE_FIXES,
        "encoded_features": [
            {"name": name, "coefficient": coefficient, "baseline": float(baseline)}
            for name, coefficient, baseline in zip(encoded_names, coefficients, encoded_baseline)
        ],
        "coefficient_map": coefficient_map,
        "intercept": intercept,
        "isotonic": {
            "x": [float(value) for value in isotonic.X_thresholds_],
            "y": [float(value) for value in isotonic.y_thresholds_],
        },
        "conformal": {
            "alpha": ALPHA,
            "q_hat": q_hat,
            "target_coverage": 1.0 - ALPHA,
        },
        "tiers": tier_config,
        "bounds": bounds,
        "domain_by_feature": domain_map,
        "feature_labels": FEATURE_LABELS,
        "bootstrap": {
            "n": len(bootstrap_vectors),
            "coefficients": bootstrap_vectors,
            "note": (
                "Bootstrap coefficient vectors use the fixed final preprocessing; "
                "preprocessing uncertainty is not included."
            ),
        },
    }
    return {
        "params": params,
        "pipeline": pipeline,
        "best_c": best_c,
        "tier_config": tier_config,
        "oof_calibrated": oof_calibrated,
        "q_hat": q_hat,
    }


def pipeline_score(pipeline, params: dict, X: pd.DataFrame, row_id: int) -> tuple[float, float]:
    raw = float(pipeline.predict_proba(X.iloc[[row_id]])[0, 1])
    calibrated = isotonic_predict(
        raw, params["isotonic"]["x"], params["isotonic"]["y"]
    )
    return raw, calibrated


def run_parity(params: dict, pipeline, X: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    row_ids = sorted(rng.choice(len(X), size=20, replace=False).tolist())
    patients = []
    for row_id in row_ids:
        record = {"row_id": int(row_id)}
        for column in X.columns:
            value = X.iloc[row_id][column]
            record[column] = None if pd.isna(value) else value.item() if hasattr(value, "item") else value
        patients.append(record)
    json_dump({"n": len(patients), "patients": patients}, PATIENTS_PATH)
    demo_records = [dict(patient) for patient in patients[:3]]
    DEMO_PATIENTS_PATH.write_text(
        "window.DEMO_PATIENTS = "
        + json.dumps(demo_records, ensure_ascii=False, separators=(",", ":"))
        + ";\n",
        encoding="utf-8",
    )

    rows = []
    python_scores = {}
    for patient in patients:
        row_id = int(patient.pop("row_id"))
        raw = score_raw(params, patient)
        calibrated = score_calibrated(params, patient)
        pipeline_raw, pipeline_calibrated = pipeline_score(pipeline, params, X, row_id)
        low, high = score_interval(params, patient)
        python_scores[row_id] = calibrated
        rows.append(
            {
                "row_id": row_id,
                "exported_raw": raw,
                "pipeline_raw": pipeline_raw,
                "exported_calibrated": calibrated,
                "pipeline_calibrated": pipeline_calibrated,
                "interval_low": low,
                "interval_high": high,
                "raw_gap": abs(raw - pipeline_raw),
                "calibrated_gap": abs(calibrated - pipeline_calibrated),
            }
        )
    parity = pd.DataFrame(rows)

    # Node check against the same 20 patients.
    node_script = SITE.parent / "tools" / "js_parity.js"
    node_script.parent.mkdir(parents=True, exist_ok=True)
    node_script.write_text(
        """const fs = require('fs');
const path = require('path');
const params = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const payload = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
require(path.join(__dirname, '..', 'site', 'score_model.js'));
const scores = payload.patients.map((patient) => {
  const copy = Object.assign({}, patient);
  const rowId = copy.row_id;
  delete copy.row_id;
  return {row_id: rowId, score: globalThis.CARP_SCORE.score(params, copy)};
});
fs.writeFileSync(process.argv[4], JSON.stringify(scores));
""",
        encoding="utf-8",
    )
    node_output = REPORTS / "js_parity_scores.json"
    subprocess.run(
        [
            "node",
            str(node_script),
            str(PARAMS_PATH),
            str(PATIENTS_PATH),
            str(node_output),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    js_scores = {
        int(item["row_id"]): float(item["score"])
        for item in json.loads(node_output.read_text(encoding="utf-8"))
    }
    parity["js_calibrated"] = parity["row_id"].map(js_scores)
    parity["js_gap"] = (parity["js_calibrated"] - parity["exported_calibrated"]).abs()
    parity["python_js_gap"] = (
        parity["exported_calibrated"] - parity["js_calibrated"]
    ).abs()
    return parity


def main() -> None:
    ensure_dirs()
    check_data_hashes()
    X, y, _ = load_zas()
    print("[final] fitting LogReg on all 303 rows")
    result = fit_final_model()
    params = result["params"]
    json_dump(params, PARAMS_PATH)
    PARAMS_JS_PATH.write_text(
        "window.MODEL_PARAMS = "
        + json.dumps(params, ensure_ascii=False, separators=(",", ":"))
        + ";\n",
        encoding="utf-8",
    )
    joblib.dump({"pipeline": result["pipeline"], "params": params}, MODEL_PATH)
    parity = run_parity(params, result["pipeline"], X)
    checks = pd.DataFrame(
        [
            {
                "check": "python_exported_vs_pipeline_raw_max",
                "value": float(parity["raw_gap"].max()),
                "passed": bool(parity["raw_gap"].max() <= 1e-6),
                "tolerance": 1e-6,
            },
            {
                "check": "python_exported_vs_pipeline_calibrated_max",
                "value": float(parity["calibrated_gap"].max()),
                "passed": bool(parity["calibrated_gap"].max() <= 1e-6),
                "tolerance": 1e-6,
            },
            {
                "check": "javascript_vs_python_calibrated_max",
                "value": float(parity["js_gap"].max()),
                "passed": bool(parity["js_gap"].max() <= 1e-6),
                "tolerance": 1e-6,
            },
            {
                "check": "n_parity_patients",
                "value": len(parity),
                "passed": len(parity) == 20,
                "tolerance": "",
            },
        ]
    )
    write_csv(parity, REPORTS / "final_model_parity.csv")
    write_csv(checks, PARITY_PATH)
    print(checks.to_string(index=False))
    print(f"[saved] {PARAMS_PATH.relative_to(SITE.parent)}")
    print(f"[saved] {PARAMS_JS_PATH.relative_to(SITE.parent)}")
    print(f"[saved] {DEMO_PATIENTS_PATH.relative_to(SITE.parent)}")
    print(f"[saved] {TIERS_API_PATH.relative_to(CONFIGS.parent)}")
    print(f"[saved] {MODEL_PATH.relative_to(MODELS.parent)}")
    print(
        f"Final C={params['best_c']}, q_hat={params['conformal']['q_hat']:.4f}, "
        f"tiers Low<{params['tiers']['low_cutoff']:.4f} High>={params['tiers']['high_cutoff']:.4f}"
    )
    if not bool(checks["passed"].all()):
        raise RuntimeError("parity checks failed")


if __name__ == "__main__":
    main()
