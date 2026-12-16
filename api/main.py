"""FastAPI scoring service for the final CARP demo model.

The arithmetic is the exported pure-Python scorer, so the API, the browser and
the parity tests all use the same parameters.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.final_model import (
    encode_patient,
    patient_contributions,
    score_calibrated,
    score_interval,
    score_raw,
)
from src.recommend import load_config, recommend_for_patient
from src.stage6_common import conformal_set

ROOT = Path(__file__).resolve().parents[1]
PARAMS_PATH = ROOT / "site" / "model_params.json"
DISCLAIMER = (
    "Research prototype, not clinical advice. This output is for demonstration "
    "and audit only; it is not a diagnosis and must not be used to guide care."
)

if not PARAMS_PATH.exists():
    raise RuntimeError(f"missing {PARAMS_PATH}; run python -m src.final_model first")
PARAMS = json.loads(PARAMS_PATH.read_text(encoding="utf-8"))
BOUNDS = {item["name"]: item for item in PARAMS["bounds"]["features"]}
RECOMMENDATION_CONFIG = load_config()

app = FastAPI(
    title="CARP demo risk service",
    version="1.0.0",
    description=(
        "Research prototype. Scores one patient with the exported final LogReg "
        "and returns a calibrated risk, tier, conformal set, interval and review prompts."
    ),
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    features: dict[str, Any] = Field(default_factory=dict)


def validate_features(features: dict[str, Any]) -> None:
    unknown = sorted(set(features) - set(BOUNDS))
    if unknown:
        raise HTTPException(
            status_code=422,
            detail=f"unknown feature(s): {unknown}; see GET /model-info for the schema",
        )
    for name, value in features.items():
        if value is None:
            continue
        item = BOUNDS[name]
        if item["kind"] == "numeric":
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise HTTPException(
                    status_code=422,
                    detail=f"{name} must be numeric, got {type(value).__name__}",
                )
            if not math.isfinite(float(value)):
                raise HTTPException(status_code=422, detail=f"{name} must be finite")
            if float(value) < item["min"] or float(value) > item["max"]:
                raise HTTPException(
                    status_code=422,
                    detail=(
                        f"{name}={value} is outside the observed training range "
                        f"[{item['min']}, {item['max']}]"
                    ),
                )
        else:
            allowed = set(item["categories"])
            fixes = PARAMS.get("value_fixes", {}).get(name, {})
            allowed.update(fixes.values())
            if str(value) not in allowed:
                raise HTTPException(
                    status_code=422,
                    detail=f"{name}={value!r} is not one of {sorted(allowed)}",
                )


def tier_for(probability: float) -> str:
    if probability < float(PARAMS["tiers"]["low_cutoff"]):
        return "Low"
    if probability >= float(PARAMS["tiers"]["high_cutoff"]):
        return "High"
    return "Moderate"


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": PARAMS["model"], "disclaimer": DISCLAIMER}


@app.get("/model-info")
def model_info() -> dict:
    return {
        "model": PARAMS["model"],
        "feature_set": PARAMS["feature_set"],
        "n_train": PARAMS["n_train"],
        "best_c": PARAMS["best_c"],
        "cv_metrics": PARAMS["cv_metrics"],
        "oof_auc_calibrated": PARAMS["oof_auc_calibrated"],
        "external_core5_stt_auc": PARAMS["external_core5_stt_auc"],
        "conformal": PARAMS["conformal"],
        "oof_conformal_coverage": PARAMS["oof_conformal_coverage"],
        "tiers": PARAMS["tiers"],
        "n_features": len(BOUNDS),
        "bounds": PARAMS["bounds"],
        "disclaimer": DISCLAIMER,
        "notes": [
            "Reported CV metrics are from the Stage 2 nested cross-validation, not from the final all-data fit.",
            "The interval is a 95% percentile interval over bootstrap coefficient vectors with fixed preprocessing.",
            "The conformal set uses the raw probability, matching Stage 5a; the risk is isotonic-calibrated.",
        ],
    }


@app.post("/predict")
def predict(request: PredictRequest) -> dict:
    features = dict(request.features)
    validate_features(features)
    raw = score_raw(PARAMS, features)
    risk = score_calibrated(PARAMS, features)
    low, high = score_interval(PARAMS, features)
    sets, uncertain = conformal_set(np.asarray([raw]), float(PARAMS["conformal"]["q_hat"]))
    contributions = patient_contributions(PARAMS, features)
    contributions.sort(key=lambda item: item["contribution"], reverse=True)
    raising = [item for item in contributions if item["contribution"] > 0][:5]
    lowering = list(reversed([item for item in contributions if item["contribution"] < 0]))[:5]
    domain_sums = {domain: 0.0 for domain in ("demographics", "symptoms_exam", "ecg", "lab_echo")}
    for item in contributions:
        domain = PARAMS["domain_by_feature"].get(item["feature"])
        if domain:
            domain_sums[domain] += item["contribution"]
    top_domain = max(domain_sums, key=lambda key: abs(domain_sums[key]))
    tier = tier_for(risk)
    suggestions = recommend_for_patient(
        {"tier": tier, "top_domain": top_domain, "uncertain": bool(uncertain[0])},
        RECOMMENDATION_CONFIG,
    )
    missing = sorted(set(BOUNDS) - set(features))
    return {
        "risk": float(risk),
        "risk_pct": round(float(risk) * 100.0, 1),
        "raw_probability": float(raw),
        "tier": tier,
        "conformal_set": str(sets[0]),
        "uncertain": bool(uncertain[0]),
        "interval": {
            "low": float(low),
            "high": float(high),
            "level": 0.95,
            "method": "bootstrap coefficients, fixed preprocessing",
        },
        "raising_factors": raising,
        "lowering_factors": lowering,
        "domain_contributions": domain_sums,
        "top_domain": top_domain,
        "suggestions": suggestions,
        "n_missing_features": len(missing),
        "missing_features": missing,
        "disclaimer": DISCLAIMER,
    }


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
