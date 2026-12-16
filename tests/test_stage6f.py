"""Stage 6f tests: EDA recomputation, bounds, recommendations, determinism."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from src import stage6f
from src.stage6_common import REPORTS, write_csv


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(REPORTS / name)


def test_class_balance_recomputed_from_processed_cohorts():
    balance = read("stage6f_eda.csv")
    zas = pd.read_csv("data/processed/zas_clean.csv")
    hd = pd.read_csv("data/processed/hd_clean.csv")
    rows = {(row.dataset, row.site): row for row in balance.itertuples()}

    zas_row = rows[("ZAS", "all")]
    assert int(zas_row.n) == len(zas) == 303
    assert int(zas_row.n_cad) == int(zas["target"].sum()) == 216
    assert abs(zas_row.prevalence - float(zas["target"].mean())) < 1e-9

    for site in ("cleveland", "hungarian", "switzerland", "va"):
        subset = hd[hd["site"] == site]
        row = rows[("HD", site)]
        assert int(row.n) == len(subset)
        assert int(row.n_cad) == int(subset["target"].sum())
        assert int(row.n_normal) == int((subset["target"] == 0).sum())
        assert abs(row.prevalence - float(subset["target"].mean())) < 1e-9

    pooled = rows[("HD", "pooled")]
    assert int(pooled.n) == len(hd) == 920
    assert int(pooled.n_cad) == int(hd["target"].sum())
    assert int(pooled.n_cad + pooled.n_normal) == int(pooled.n)


def test_skew_table_recomputed_for_numeric_features():
    X = pd.read_csv("data/processed/zas_clean.csv").drop(columns=["target"])
    table = read("stage6f_skew.csv")
    assert len(table) == len(stage6f.numeric_columns(X))
    assert int(table["flag_abs_skew_gt_1"].sum()) == 18
    for feature in ("TG", "PLT", "FBS", "EX-Smoker"):
        row = table[table["feature"] == feature].iloc[0]
        series = X[feature].dropna().astype(float)
        assert int(row["n"]) == len(series)
        assert abs(float(row["mean"]) - series.mean()) < 1e-9
        assert abs(float(row["median"]) - series.median()) < 1e-9
        assert abs(float(row["sd"]) - series.std()) < 1e-9
        assert abs(float(row["skew"]) - series.skew()) < 1e-9
        assert bool(row["flag_abs_skew_gt_1"]) == (abs(series.skew()) > 1.0)


def test_bounds_rebuild_exactly_and_flag_constant_feature():
    X, y, raw = stage6f.load_zas()
    built = stage6f.build_bounds(X, raw)
    saved = json.loads(open("configs/feature_bounds.json", encoding="utf-8").read())
    assert built == saved
    assert built["n_rows"] == 303
    assert len(built["features"]) == 55
    by_name = {item["name"]: item for item in built["features"]}
    assert by_name["Exertional CP"]["used_in_model"] is False
    assert by_name["Exertional CP"]["categories"] == ["N"]
    assert by_name["Sex"]["categories"] == ["Fmale", "Male"]
    assert by_name["Age"]["min"] == float(X["Age"].min())
    assert by_name["Age"]["max"] == float(X["Age"].max())
    assert "target" not in by_name and "site" not in by_name
    assert sum(item["used_in_model"] for item in built["features"]) == 54


def test_bounds_are_zas_only_not_external_pooled():
    X, y, raw = stage6f.load_zas()
    built = stage6f.build_bounds(X, raw)
    assert built["source"].startswith("data/processed/zas_clean.csv")
    assert built["n_rows"] == 303
    names = {item["name"] for item in built["features"]}
    assert "target" not in names
    assert "site" not in names
    # The bounds describe the 303 ZAS rows, not the 1,223 pooled rows.
    assert built["n_rows"] != 303 + 920


def test_eda_tables_and_bounds_are_bitwise_deterministic(tmp_path):
    X, y, raw = stage6f.load_zas()
    first = stage6f.skew_table(X)
    second = stage6f.skew_table(X)
    for name, frame in (("a_skew.csv", first), ("b_skew.csv", second)):
        write_csv(frame, tmp_path / name)
    assert hashlib.sha256((tmp_path / "a_skew.csv").read_bytes()).hexdigest() == hashlib.sha256(
        (tmp_path / "b_skew.csv").read_bytes()
    ).hexdigest()

    bounds_a = json.dumps(stage6f.build_bounds(X, raw), sort_keys=True)
    bounds_b = json.dumps(stage6f.build_bounds(X, raw), sort_keys=True)
    assert hashlib.sha256(bounds_a.encode()).hexdigest() == hashlib.sha256(
        bounds_b.encode()
    ).hexdigest()

    balance_a = stage6f.class_balance().to_csv(index=False)
    balance_b = stage6f.class_balance().to_csv(index=False)
    assert hashlib.sha256(balance_a.encode()).hexdigest() == hashlib.sha256(
        balance_b.encode()
    ).hexdigest()
