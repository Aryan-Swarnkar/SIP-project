"""Stage 6f recommendation tests: lint, coverage, domain match, determinism."""

from __future__ import annotations

import hashlib

import pandas as pd

from src import recommend
from src.stage6_common import REPORTS


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(REPORTS / name)


def test_lint_catches_deliberate_negative_control_and_config_is_clean():
    config = recommend.load_config()
    terms = list(config["forbidden_terms"])
    assert len(terms) == 23
    assert recommend.lint_text("Start aspirin 75 mg daily.", terms) == ["aspirin", "start"]
    assert recommend.lint_text("Continue routine clinical assessment.", terms) == []

    lint = read("stage6f_lint.csv")
    control = lint[lint["source"] == "negative_control"]
    assert len(control) == 1
    assert bool(control["passed"].iloc[0]) is False
    configured = lint[lint["source"] != "negative_control"]
    assert configured["passed"].all()
    assert configured["forbidden_terms"].isna().all()


def test_every_patient_has_a_domain_matched_prompt_and_lean_wording():
    long, summary, lint, coverage = recommend.build_recommendations()
    assert len(long) == 969
    assert long["row_id"].nunique() == 303
    assert set(long["category"]) == {"tier", "domain", "uncertain"}

    domain_rows = long[long["category"] == "domain"]
    assert len(domain_rows) == 303
    assert (domain_rows["domain"] == long.loc[domain_rows.index, "top_domain"]).all()

    uncertain_rows = long[long["category"] == "uncertain"]
    assert len(uncertain_rows) == int(long.loc[uncertain_rows.index, "uncertain"].sum())
    assert uncertain_rows["uncertain"].all()

    per_patient = long.groupby("row_id")["category"].apply(set)
    assert per_patient.map(lambda value: "tier" in value).all()
    assert per_patient.map(lambda value: "domain" in value).all()

    assert coverage["share_of_tier"].eq(1.0).all()
    assert int(coverage["tier_n"].sum()) == 303
    assert int(coverage["n_patients_with_suggestions"].sum()) == 303
    assert len(summary) == 9

    config = recommend.load_config()
    terms = list(config["forbidden_terms"])
    for text in long["text"].dropna().unique():
        assert recommend.lint_text(str(text), terms) == []


def test_uncertain_prompt_toggle_for_single_patient():
    config = recommend.load_config()
    base = {
        "tier": "Moderate",
        "top_domain": "ecg",
        "uncertain": False,
    }
    confident = recommend.recommend_for_patient(pd.Series(base), config)
    assert [item["category"] for item in confident] == ["tier", "tier", "domain"]
    assert confident[-1]["domain"] == "ecg"

    uncertain = recommend.recommend_for_patient(
        pd.Series({**base, "uncertain": True}), config
    )
    assert [item["category"] for item in uncertain] == [
        "tier",
        "tier",
        "domain",
        "uncertain",
    ]


def test_saved_recommendations_match_rebuild_and_are_deterministic():
    first = recommend.build_recommendations()
    second = recommend.build_recommendations()
    names = (
        "patient_recommendations.csv",
        "stage6f_recommendation_summary.csv",
        "stage6f_lint.csv",
        "stage6f_recommendation_coverage.csv",
    )
    for name, left, right in zip(names, first, second):
        left_bytes = left.to_csv(index=False).encode()
        right_bytes = right.to_csv(index=False).encode()
        assert hashlib.sha256(left_bytes).hexdigest() == hashlib.sha256(
            right_bytes
        ).hexdigest()
        if name != "patient_recommendations.csv":
            saved = read(name)
            assert left.shape == saved.shape
            assert list(left.columns) == list(saved.columns)
    assert first[0].equals(second[0])
