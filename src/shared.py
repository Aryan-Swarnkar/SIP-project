"""Shared cross-cohort feature mapping for Stage 4.

The two UCI cohorts use different column names, codings and missingness
conventions.  This module is the single place where the five core shared
features (and the optional ST-T sensitivity feature) are defined.  It is a
sklearn transformer so the mapping, imputation and scaling all live inside the
model pipeline and are fitted only on the training rows.

The raw/processed CSVs are never edited.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

ROOT = Path(__file__).resolve().parents[1]
ZAS_PATH = ROOT / "data" / "processed" / "zas_clean.csv"
HD_PATH = ROOT / "data" / "processed" / "hd_clean.csv"
REPORT_PATH = ROOT / "reports" / "shared_features.md"

CORE_FEATURES = ("age", "sex", "sbp", "high_fbs", "typical_cp")
STT_FEATURE = "stt"
CORE_FLAGS = ("sbp_missing", "high_fbs_missing")
STT_FLAG = "stt_missing"

_ZAS_CORE_KEYS = ("Age", "Sex", "BP", "FBS", "Typical Chest Pain")
_ZAS_STT_KEYS = ("St Depression", "Tinversion")
_HD_CORE_KEYS = ("age", "sex", "trestbps", "fbs", "cp")
_HD_STT_KEYS = ("restecg",)


class SharedFeatureBuilder(BaseEstimator, TransformerMixin):
    """Map either cohort's schema to the shared numeric feature frame.

    Parameters
    ----------
    include_stt:
        If True, add the rough ST-T abnormality proxy.  The core five features
        are always produced.

    The transformer detects the source schema from the columns, not from the
    row values.  This means one fitted pipeline can be applied to ZAS rows and
    HD rows without refitting.  Missing values are left as NaN for the
    downstream median imputer; deterministic missing-indicator columns are
    added here because a ZAS-only training fold has no missing values for the
    imputer to learn indicators from.
    """

    def __init__(self, include_stt: bool = True) -> None:
        self.include_stt = include_stt

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "SharedFeatureBuilder":
        self._validate_frame(X)
        self.feature_names_out_ = self._output_columns()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        self._validate_frame(X)
        source = self._detect_source(X)
        if source == "zas":
            frame = self._from_zas(X)
        else:
            frame = self._from_hd(X)
        return frame.loc[:, self._output_columns()].reset_index(drop=True)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        columns = getattr(self, "feature_names_out_", None)
        if columns is None:
            columns = self._output_columns()
        return np.asarray(columns, dtype=object)

    def _output_columns(self) -> list[str]:
        columns = list(CORE_FEATURES)
        if self.include_stt:
            columns.append(STT_FEATURE)
        columns.extend(CORE_FLAGS)
        if self.include_stt:
            columns.append(STT_FLAG)
        return columns

    def _detect_source(self, X: pd.DataFrame) -> str:
        is_zas = all(column in X.columns for column in _ZAS_CORE_KEYS)
        is_hd = all(column in X.columns for column in _HD_CORE_KEYS)
        if is_zas and is_hd:
            raise ValueError("ambiguous schema: both ZAS and HD key columns are present")
        if is_zas:
            return "zas"
        if is_hd:
            return "hd"
        raise ValueError(
            "unrecognised cohort schema; expected either ZAS columns "
            f"{list(_ZAS_CORE_KEYS)} or HD columns {list(_HD_CORE_KEYS)}"
        )

    def _validate_frame(self, X: pd.DataFrame) -> None:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("SharedFeatureBuilder expects a pandas DataFrame")
        source = self._detect_source(X)
        required = _ZAS_CORE_KEYS if source == "zas" else _HD_CORE_KEYS
        missing = [column for column in required if column not in X.columns]
        if self.include_stt:
            stt_required = _ZAS_STT_KEYS if source == "zas" else _HD_STT_KEYS
            missing.extend(column for column in stt_required if column not in X.columns)
        if missing:
            raise ValueError(f"missing required columns for {source}: {sorted(set(missing))}")

    @staticmethod
    def _check_binary(series: pd.Series, name: str) -> None:
        values = set(series.dropna().unique().tolist())
        if not values.issubset({0, 1}):
            raise ValueError(f"{name} must be 0/1 (or missing), found {sorted(values)}")

    def _from_zas(self, X: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=X.index)
        out["age"] = pd.to_numeric(X["Age"], errors="coerce")

        sex = X["Sex"].replace({"Fmale": "Female"})
        unexpected = set(sex.dropna().astype(str).unique()) - {"Male", "Female"}
        if unexpected:
            raise ValueError(f"unexpected ZAS Sex values after typo fix: {sorted(unexpected)}")
        out["sex"] = sex.map({"Male": 1.0, "Female": 0.0}).astype(float)

        out["sbp"] = pd.to_numeric(X["BP"], errors="coerce")
        fbs = pd.to_numeric(X["FBS"], errors="coerce")
        out["high_fbs"] = pd.Series(
            np.where(fbs.isna(), np.nan, (fbs > 120).astype(float)), index=X.index
        )
        out["typical_cp"] = pd.to_numeric(X["Typical Chest Pain"], errors="coerce")
        self._check_binary(out["typical_cp"], "ZAS Typical Chest Pain")

        if self.include_stt:
            depression = pd.to_numeric(X["St Depression"], errors="coerce")
            inversion = pd.to_numeric(X["Tinversion"], errors="coerce")
            both_missing = depression.isna() & inversion.isna()
            stt = ((depression == 1) | (inversion == 1)).astype(float)
            stt[both_missing] = np.nan
            out["stt"] = stt

        out["sbp_missing"] = out["sbp"].isna().astype(int)
        out["high_fbs_missing"] = out["high_fbs"].isna().astype(int)
        if self.include_stt:
            out["stt_missing"] = out["stt"].isna().astype(int)
        return out

    def _from_hd(self, X: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=X.index)
        out["age"] = pd.to_numeric(X["age"], errors="coerce")

        sex = pd.to_numeric(X["sex"], errors="coerce")
        self._check_binary(sex, "HD sex")
        out["sex"] = sex.astype(float)

        sbp = pd.to_numeric(X["trestbps"], errors="coerce")
        # UCI HD uses 0 for "not recorded" in one VA row.  Treat it as missing.
        out["sbp"] = sbp.mask(sbp == 0)

        fbs = pd.to_numeric(X["fbs"], errors="coerce")
        self._check_binary(fbs, "HD fbs")
        out["high_fbs"] = fbs.astype(float)

        cp = pd.to_numeric(X["cp"], errors="coerce")
        unexpected_cp = set(cp.dropna().unique().tolist()) - {1, 2, 3, 4}
        if unexpected_cp:
            raise ValueError(f"unexpected HD cp values: {sorted(unexpected_cp)}")
        out["typical_cp"] = pd.Series(
            np.where(cp.isna(), np.nan, (cp == 1).astype(float)), index=X.index
        )

        if self.include_stt:
            restecg = pd.to_numeric(X["restecg"], errors="coerce")
            unexpected_ecg = set(restecg.dropna().unique().tolist()) - {0, 1, 2}
            if unexpected_ecg:
                raise ValueError(f"unexpected HD restecg values: {sorted(unexpected_ecg)}")
            out["stt"] = pd.Series(
                np.where(restecg.isna(), np.nan, (restecg == 1).astype(float)),
                index=X.index,
            )

        out["sbp_missing"] = out["sbp"].isna().astype(int)
        out["high_fbs_missing"] = out["high_fbs"].isna().astype(int)
        if self.include_stt:
            out["stt_missing"] = out["stt"].isna().astype(int)
        return out


def load_cohorts() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the processed cohorts and validate their labels/sites."""
    zas = pd.read_csv(ZAS_PATH)
    hd = pd.read_csv(HD_PATH)
    for name, frame in (("ZAS", zas), ("HD", hd)):
        if "target" not in frame.columns:
            raise RuntimeError(f"{name} has no target column")
        if sorted(frame["target"].dropna().unique().tolist()) != [0, 1]:
            raise RuntimeError(f"{name} target must be 0/1")
    if "site" not in hd.columns:
        raise RuntimeError("HD has no site column")
    return zas, hd


def _distribution(series: pd.Series, binary: bool) -> str:
    missing = int(series.isna().sum())
    if binary:
        counts = series.value_counts(dropna=True).sort_index()
        parts = [f"{int(value)}: {int(counts.get(value, 0))}" for value in (0, 1)]
        if missing:
            parts.append(f"missing: {missing}")
        return "; ".join(parts)
    valid = series.dropna()
    if valid.empty:
        return f"all missing ({missing})"
    text = f"{valid.mean():.1f} ({valid.min():.0f}-{valid.max():.0f})"
    if missing:
        text += f"; missing: {missing}"
    return text


def mapping_frame() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return the mapping table plus transformed ZAS/HD frames for inspection."""
    zas, hd = load_cohorts()
    builder = SharedFeatureBuilder(include_stt=True)
    zas_shared = builder.fit_transform(zas)
    hd_shared = builder.transform(hd)

    rows = [
        {
            "canonical": "age",
            "role": "core",
            "ZAS source": "Age",
            "HD source": "age",
            "coding": "years",
            "ZAS values": _distribution(zas_shared["age"], binary=False),
            "HD values": _distribution(hd_shared["age"], binary=False),
        },
        {
            "canonical": "sex",
            "role": "core",
            "ZAS source": "Sex",
            "HD source": "sex",
            "coding": "Male=1, Female=0; ZAS Fmale -> Female",
            "ZAS values": _distribution(zas_shared["sex"], binary=True),
            "HD values": _distribution(hd_shared["sex"], binary=True),
        },
        {
            "canonical": "sbp",
            "role": "core",
            "ZAS source": "BP",
            "HD source": "trestbps",
            "coding": "systolic BP, mmHg; HD 0 -> missing",
            "ZAS values": _distribution(zas_shared["sbp"], binary=False),
            "HD values": _distribution(hd_shared["sbp"], binary=False),
        },
        {
            "canonical": "high_fbs",
            "role": "core",
            "ZAS source": "FBS",
            "HD source": "fbs",
            "coding": "ZAS FBS > 120 -> 1; HD already 0/1",
            "ZAS values": _distribution(zas_shared["high_fbs"], binary=True),
            "HD values": _distribution(hd_shared["high_fbs"], binary=True),
        },
        {
            "canonical": "typical_cp",
            "role": "core",
            "ZAS source": "Typical Chest Pain",
            "HD source": "cp",
            "coding": "ZAS 0/1; HD cp==1 -> 1, cp 2-4 -> 0",
            "ZAS values": _distribution(zas_shared["typical_cp"], binary=True),
            "HD values": _distribution(hd_shared["typical_cp"], binary=True),
        },
        {
            "canonical": "stt",
            "role": "sensitivity only",
            "ZAS source": "St Depression or Tinversion",
            "HD source": "restecg",
            "coding": "ZAS either ==1 -> 1; HD restecg==1 -> 1; rough proxy",
            "ZAS values": _distribution(zas_shared["stt"], binary=True),
            "HD values": _distribution(hd_shared["stt"], binary=True),
        },
    ]
    mapping = pd.DataFrame(rows)
    return mapping, zas_shared, hd_shared


def write_shared_report(verbose: bool = True) -> Path:
    """Write reports/shared_features.md and print a compact summary."""
    mapping, zas_shared, hd_shared = mapping_frame()
    zas, hd = load_cohorts()

    site_counts = hd.groupby("site")["target"].agg(["size", "sum"])
    site_lines = [
        f"| {site} | {int(row['size'])} | {int(row['sum'])} | "
        f"{row['sum'] / row['size']:.3f} |"
        for site, row in site_counts.iterrows()
    ]

    stt_zas = (
        (pd.to_numeric(zas["St Depression"], errors="coerce") == 1)
        | (pd.to_numeric(zas["Tinversion"], errors="coerce") == 1)
    )
    hd_trestbps_zero = int((pd.to_numeric(hd["trestbps"], errors="coerce") == 0).sum())
    hd_trestbps_missing = int(pd.to_numeric(hd["trestbps"], errors="coerce").isna().sum())
    hd_fbs_missing = int(pd.to_numeric(hd["fbs"], errors="coerce").isna().sum())
    hd_restecg_missing = int(pd.to_numeric(hd["restecg"], errors="coerce").isna().sum())

    lines = [
        "# Shared features for cross-hospital testing (Stage 4)",
        "",
        "This file is generated by `python -m src.shared` from "
        "`data/processed/zas_clean.csv` and `data/processed/hd_clean.csv`. "
        "The processed files are not modified.",
        "",
        "## Mapping table",
        "",
        "| canonical | role | ZAS source | HD source | coding | ZAS values | HD values |",
        "|---|---|---|---|---|---|---|",
    ]
    for _, row in mapping.iterrows():
        lines.append(
            f"| `{row['canonical']}` | {row['role']} | `{row['ZAS source']}` | "
            f"`{row['HD source']}` | {row['coding']} | {row['ZAS values']} | "
            f"{row['HD values']} |"
        )

    lines += [
        "",
        "Binary distributions are shown as `0: n; 1: n` with missing counts where "
        "present. Continuous distributions are mean (min-max).",
        "",
        "## Final shared-feature count",
        "",
        "- **Core five:** `age`, `sex`, `sbp`, `high_fbs`, `typical_cp`.",
        "- **Sensitivity set:** core five + `stt` = **6 shared clinical features**.",
        "- The model matrices also contain deterministic missing indicators "
        "(`sbp_missing`, `high_fbs_missing`, and `stt_missing` when `stt` is "
        "included), giving **7 inputs for core5** and **9 inputs for core5+STT**. "
        "These flags are always present so a ZAS-trained pipeline can receive "
        "HD missingness without refitting an imputer on the test cohort.",
        "",
        "## Columns I was unsure about",
        "",
        "**`stt` is the only genuinely uncertain mapping.** ZAS defines it from "
        "either `St Depression == 1` or `Tinversion == 1`; HD uses `restecg == 1`, "
        "the UCI code for ST-T wave abnormality. These are related but not the "
        "same construct: ZAS combines two ECG findings, while HD supplies one "
        "three-level ECG variable. Treat `core5+STT` as a sensitivity analysis, "
        "not a clinically equivalent feature set.",
        "",
        "`typical_cp` is definitionally close but not identical: ZAS has a binary "
        "`Typical Chest Pain` variable, while HD `cp == 1` is typical angina. The "
        "prevalences are very different (ZAS 164/303 = 54.1%; HD 46/920 = 5.0%), "
        "so this feature is a major source of cross-cohort shift. `high_fbs` is "
        "the same >120 mg/dl idea, but ZAS stores the glucose value and HD stores "
        "an already-binarised flag. `sex` is exact after fixing the ZAS `Fmale` "
        "typo.",
        "",
        "## Data checks",
        "",
        f"- ZAS: {len(zas)} patients, {int(zas['target'].sum())} CAD / "
        f"{int((zas['target'] == 0).sum())} normal. `Fmale` -> `Female` affects "
        f"{int((zas['Sex'] == 'Fmale').sum())} rows.",
        f"- HD: {len(hd)} patients, {int(hd['target'].sum())} disease / "
        f"{int((hd['target'] == 0).sum())} normal.",
        f"- HD `trestbps`: {hd_trestbps_missing} NaN plus {hd_trestbps_zero} zero "
        "value; zeros are mapped to missing.",
        f"- HD `fbs`: {hd_fbs_missing} missing; `restecg`: {hd_restecg_missing} missing.",
        f"- ZAS ST-T either-finding positive: {int(stt_zas.sum())} / {len(zas)}. "
        "The actual ZAS column is `St Depression` (lowercase `t`), not `ST Depression`; "
        "`Tinversion` is also the source spelling.",
        "",
        "HD site counts:",
        "",
        "| site | n | disease | observed rate |",
        "|---|---|---|---|",
        *site_lines,
        "",
        "## Pipeline",
        "",
        "`SharedFeatureBuilder -> SimpleImputer(median) -> "
        "[StandardScaler for LogReg] -> model`",
        "",
        "Everything is fitted inside the training pipeline. The builder is "
        "schema-aware: it detects ZAS vs HD from column names, so the same fitted "
        "pipeline can predict on the other cohort.",
        "",
    ]

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")

    if verbose:
        print(mapping.to_string(index=False))
        print(f"\nCore shared features: {len(CORE_FEATURES)}")
        print(f"Shared with ST-T sensitivity feature: {len(CORE_FEATURES) + 1}")
        print("Unsure: stt (ZAS ST depression/T inversion vs HD restecg==1; rough proxy)")
        print(f"[saved] {REPORT_PATH.relative_to(ROOT)}")
    return REPORT_PATH


def main() -> None:
    parser = argparse.ArgumentParser(description="Write the Stage 4 shared-feature mapping.")
    parser.add_argument("--quiet", action="store_true", help="write the file without printing the table")
    args = parser.parse_args()
    write_shared_report(verbose=not args.quiet)


if __name__ == "__main__":
    main()
