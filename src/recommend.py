"""Stage 6f (part 2): tier/domain review prompts with a wording lint."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd
import yaml

from src.stage6_common import (
    DOMAIN_LABELS,
    REPORTS,
    SITE,
    json_dump,
    print_summary,
    print_table,
    write_csv,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "recommendations.yaml"
EXPLANATIONS_PATH = REPORTS / "patient_explanations.csv"
LONG_PATH = REPORTS / "patient_recommendations.csv"
SUMMARY_PATH = REPORTS / "stage6f_recommendation_summary.csv"
LINT_PATH = REPORTS / "stage6f_lint.csv"
SITE_PATH = SITE / "patient_recommendations.json"


def load_config() -> dict:
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


def lint_text(text: str, terms: list[str]) -> list[str]:
    found = []
    for term in terms:
        pattern = r"\b" + re.escape(term).replace(r"\ ", r"\s+") + r"\b"
        if re.search(pattern, text, flags=re.IGNORECASE):
            found.append(term)
    return found


def lint_config(config: dict) -> pd.DataFrame:
    terms = list(config["forbidden_terms"])
    rows = []
    for tier, block in config["tiers"].items():
        for suggestion in block["suggestions"]:
            rows.append(
                {
                    "source": f"tier:{tier}",
                    "text": suggestion,
                    "forbidden_terms": ", ".join(lint_text(suggestion, terms)),
                }
            )
    for domain, block in config["domains"].items():
        rows.append(
            {
                "source": f"domain:{domain}",
                "text": block["prompt"],
                "forbidden_terms": ", ".join(lint_text(block["prompt"], terms)),
            }
        )
    rows.append(
        {
            "source": "uncertain",
            "text": config["uncertain"]["prompt"],
            "forbidden_terms": ", ".join(lint_text(config["uncertain"]["prompt"], terms)),
        }
    )
    return pd.DataFrame(rows)


def recommend_for_patient(row: pd.Series, config: dict) -> list[dict]:
    tier = str(row["tier"])
    top_domain = str(row["top_domain"])
    if tier not in config["tiers"]:
        raise KeyError(f"unknown tier {tier!r}")
    if top_domain not in config["domains"]:
        raise KeyError(f"unknown domain {top_domain!r}")
    suggestions = []
    for text in config["tiers"][tier]["suggestions"]:
        suggestions.append(
            {
                "category": "tier",
                "domain": None,
                "text": text,
            }
        )
    suggestions.append(
        {
            "category": "domain",
            "domain": top_domain,
            "text": config["domains"][top_domain]["prompt"],
        }
    )
    if bool(row["uncertain"]):
        suggestions.append(
            {
                "category": "uncertain",
                "domain": None,
                "text": config["uncertain"]["prompt"],
            }
        )
    return suggestions


def build_recommendations() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    config = load_config()
    explanations = pd.read_csv(EXPLANATIONS_PATH)
    lint_rows = lint_config(config)
    terms = list(config["forbidden_terms"])
    long_rows = []
    patient_rows = []
    for _, row in explanations.iterrows():
        suggestions = recommend_for_patient(row, config)
        domain_matches = [
            item for item in suggestions if item["domain"] is not None
        ]
        if any(item["domain"] != row["top_domain"] for item in domain_matches):
            raise RuntimeError(f"row {row['row_id']}: domain prompt does not match top domain")
        for item in suggestions:
            found = lint_text(item["text"], terms)
            if found:
                raise RuntimeError(
                    f"row {row['row_id']}: suggestion contains forbidden terms {found}"
                )
        long_rows.extend(
            {
                "row_id": int(row["row_id"]),
                "tier": row["tier"],
                "top_domain": row["top_domain"],
                "uncertain": bool(row["uncertain"]),
                "category": item["category"],
                "domain": item["domain"] or "",
                "text": item["text"],
            }
            for item in suggestions
        )
        patient_rows.append(
            {
                "row_id": int(row["row_id"]),
                "tier": row["tier"],
                "top_domain": row["top_domain"],
                "top_domain_label": DOMAIN_LABELS[row["top_domain"]],
                "uncertain": bool(row["uncertain"]),
                "n_suggestions": len(suggestions),
                "suggestions": suggestions,
            }
        )
    long = pd.DataFrame(long_rows)
    summary = (
        long.groupby(["tier", "category"], as_index=False)
        .agg(n_suggestions=("text", "size"), n_patients=("row_id", "nunique"))
        .sort_values(["tier", "category"])
    )
    coverage = (
        long.groupby("tier")["row_id"]
        .nunique()
        .reset_index(name="n_patients_with_suggestions")
    )
    tier_counts = explanations["tier"].value_counts()
    coverage["tier_n"] = coverage["tier"].map(tier_counts).astype(int)
    coverage["share_of_tier"] = (
        coverage["n_patients_with_suggestions"] / coverage["tier_n"]
    )
    coverage["share_of_all"] = coverage["n_patients_with_suggestions"] / len(explanations)
    # Deliberate negative control for the lint.
    control = lint_text("Start aspirin 75 mg daily.", terms)
    lint_rows = pd.concat(
        [
            lint_rows,
            pd.DataFrame(
                [
                    {
                        "source": "negative_control",
                        "text": "Start aspirin 75 mg daily.",
                        "forbidden_terms": ", ".join(control),
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    lint_rows["passed"] = lint_rows["forbidden_terms"].fillna("") == ""
    return long, summary, lint_rows, coverage


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--patient", type=int, default=None)
    args = parser.parse_args()
    config = load_config()
    if args.patient is not None:
        explanations = pd.read_csv(EXPLANATIONS_PATH).set_index("row_id")
        row = explanations.loc[args.patient]
        payload = {
            "row_id": args.patient,
            "tier": row["tier"],
            "top_domain": row["top_domain"],
            "uncertain": bool(row["uncertain"]),
            "suggestions": recommend_for_patient(row, config),
            "disclaimer": config["disclaimer"],
        }
        print(json.dumps(payload, indent=2))
        return

    long, summary, lint, coverage = build_recommendations()
    write_csv(long, LONG_PATH)
    write_csv(summary, SUMMARY_PATH)
    write_csv(coverage, REPORTS / "stage6f_recommendation_coverage.csv")
    write_csv(lint, LINT_PATH)
    explanations = pd.read_csv(EXPLANATIONS_PATH)
    patients = [
        {
            "row_id": int(row["row_id"]),
            "tier": row["tier"],
            "top_domain": row["top_domain"],
            "uncertain": bool(row["uncertain"]),
            "suggestions": recommend_for_patient(row, config),
        }
        for _, row in explanations.iterrows()
    ]
    json_dump(
        {
            "available": True,
            "disclaimer": config["disclaimer"],
            "note": "Prompts for clinical review, not treatment advice.",
            "patients": patients,
        },
        SITE_PATH,
    )
    failed = lint[(~lint["passed"]) & (lint["source"] != "negative_control")]
    control = lint[lint["source"] == "negative_control"]
    if control.empty or bool(control["passed"].iloc[0]):
        raise RuntimeError("lint negative control was not caught")
    print_table("Recommendation summary", summary)
    print_table("Tier coverage", coverage)
    print_table("Wording lint (negative control must fail)", lint)
    print_summary(
        [
            f"All {len(explanations)} patients receive at least one review prompt; the long table has {len(long)} rows.",
            "Prompts depend on the tier, the top absolute SHAP domain, and the conformal uncertainty flag.",
            f"Every domain prompt matches the patient's top SHAP domain by construction; mismatches would raise, and none occurred.",
            f"The lint checked {len(config['forbidden_terms'])} forbidden terms on every prompt; the deliberate 'aspirin' control was caught, so the lint is live.",
            "No clinical action or treatment is recommended, and clinical impact was not tested.",
        ]
    )
    if len(failed) > 0:
        raise RuntimeError(f"lint failed on {len(failed)} real rows")


if __name__ == "__main__":
    main()
