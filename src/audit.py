"""Stage 1 audit: schema, missingness, duplicates, class balance, leak removal.

Reads data/raw/*.csv, prints + saves reports/audit.md, and writes the cleaned
files to data/processed/.

WHY: cleaning has to be explicit and reproducible. In particular, LAD/LCX/RCA
and Cath encode the angiographic diagnosis in UCI 411; keeping them would let a
model read the label from a feature. Heart Disease `num` is binarised to the
same 0/1 CAD target so the two cohorts share a label definition.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
REPORT_PATH = ROOT / "reports" / "audit.md"

# UCI 411 label-leak columns: LAD/LCX/RCA are the three vessel-level stenosis
# labels; Cath is the angiography result. All four are dropped (BRIEF 4.1).
ZAS_LEAK_COLUMNS = ["LAD", "LCX", "RCA", "Cath"]

HD_COLUMNS = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "num",
]

# Expected disease counts from BRIEF.md Section 4: site -> (normal, disease).
HD_EXPECTED = {
    "cleveland": (164, 139),
    "hungarian": (188, 106),
    "switzerland": (8, 115),
    "va": (51, 149),
}


def md_table(frame: pd.DataFrame, index: bool = False) -> str:
    """Render a DataFrame as a GitHub-flavoured markdown table."""
    table = frame.reset_index() if index else frame.copy()
    headers = [str(column) for column in table.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for record in table.itertuples(index=False, name=None):
        cells = []
        for value in record:
            if pd.isna(value):
                cells.append("")
            elif isinstance(value, float):
                cells.append(f"{value:.1f}")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cell.replace("|", "\\|") for cell in cells) + " |")
    return "\n".join(lines)


class Report:
    """Collect markdown lines; the exact text is printed and saved."""

    def __init__(self) -> None:
        self.lines: list[str] = []

    def heading(self, level: int, text: str) -> None:
        self.lines.extend(["", f"{'#' * level} {text}", ""])

    def para(self, text: str) -> None:
        self.lines.extend([text, ""])

    def bullets(self, items: list[str]) -> None:
        self.lines.extend([f"- {item}" for item in items])
        self.lines.append("")

    def table(self, frame: pd.DataFrame, index: bool = False) -> None:
        self.lines.extend([md_table(frame, index=index), ""])

    def render(self) -> str:
        return "\n".join(self.lines).strip() + "\n"


def audit_zas(report: Report, warnings: list[str]) -> dict:
    raw = pd.read_csv(RAW_DIR / "zas_raw.csv")

    report.heading(1, "1. Z-Alizadeh Sani extension (UCI 411) - main cohort")
    report.para(
        f"Raw file: `data/raw/zas_raw.csv` - **{raw.shape[0]} rows x {raw.shape[1]} columns**. "
        f"Total missing cells: {int(raw.isna().sum().sum())}."
    )

    report.heading(2, "Schema, unique values, missing per column")
    schema = pd.DataFrame(
        {
            "dtype": raw.dtypes.astype(str),
            "n_unique": raw.nunique(dropna=False),
            "n_missing": raw.isna().sum(),
        }
    )
    schema.index.name = "column"
    report.table(schema, index=True)

    feature_columns = [column for column in raw.columns if column not in ZAS_LEAK_COLUMNS]

    report.heading(2, "Duplicates")
    report.bullets(
        [
            f"Fully duplicated rows (all {raw.shape[1]} columns): {int(raw.duplicated().sum())}",
            f"Duplicate rows on the {len(feature_columns)} non-leak columns: "
            f"{int(raw.duplicated(subset=feature_columns).sum())}",
        ]
    )

    cath = raw["Cath"].astype(str).str.strip()
    unexpected = sorted(set(cath.unique()) - {"CAD", "Normal"})
    if unexpected:
        warnings.append(f"ZAS: unexpected Cath values {unexpected}; target coding may be wrong.")
    target = (cath == "CAD").astype(int)

    report.heading(2, "Class balance (target = Cath)")
    balance = pd.DataFrame(
        {
            "class": ["Normal (0)", "CAD (1)"],
            "n": [int((target == 0).sum()), int((target == 1).sum())],
        }
    )
    balance["pct"] = (balance["n"] / len(target) * 100).round(1)
    report.table(balance)

    report.heading(2, "Leakage removal (mandatory)")
    report.para(
        "The brief (Section 4.1) defines CAD as >=50% narrowing in at least one of "
        "LAD/LCX/RCA, and `Cath` is the angiography result. Keeping any of them "
        "would let the model read the label from a feature, so all four are dropped "
        "after the target is derived."
    )
    present_leaks = [column for column in ZAS_LEAK_COLUMNS if column in raw.columns]
    missing_leaks = sorted(set(ZAS_LEAK_COLUMNS) - set(present_leaks))
    if missing_leaks:
        warnings.append(f"ZAS: expected leak columns missing from raw data: {missing_leaks}")

    leak_rows = []
    for column in present_leaks:
        leak_rows.append(
            {
                "column": column,
                "values": str(raw[column].value_counts().to_dict()),
                "why dropped": "vessel-level stenosis label" if column != "Cath" else "angiography result / label source",
            }
        )
    report.table(pd.DataFrame(leak_rows))
    report.para(f"**Dropped from features: {', '.join(present_leaks)}.**")

    report.heading(2, "Label consistency check (Cath vs vessel-level labels)")
    vessel_cad = (raw[["LAD", "LCX", "RCA"]] == "Stenotic").any(axis=1).astype(int)
    mismatch_index = raw.index[vessel_cad != target].tolist()
    if mismatch_index:
        report.para(
            f"`Cath` and the 'any vessel stenotic' rule disagree on **{len(mismatch_index)} row(s)** "
            f"(0-based index {mismatch_index}). The brief's expected 216 CAD / 87 normal matches "
            "`Cath`, so `Cath` is kept as the label and the row is left untouched."
        )
        shown = raw.loc[mismatch_index, ["Age", "Sex", "LAD", "LCX", "RCA", "Cath"]].copy()
        shown.insert(0, "row_index", shown.index)
        report.table(shown)
        warnings.append(
            f"ZAS: {len(mismatch_index)} row(s) where Cath disagrees with vessel labels "
            f"(row index {mismatch_index}); kept Cath as label."
        )
    else:
        report.para("No disagreement between `Cath` and the vessel-level labels.")

    constant = [column for column in feature_columns if raw[column].nunique(dropna=False) <= 1]
    if constant:
        report.heading(2, "Zero-variance features")
        report.para(
            f"Constant across all rows: {', '.join(f'`{column}`' for column in constant)}. "
            "Kept in the clean file for fidelity, but must be dropped before modelling."
        )
        warnings.append(f"ZAS: zero-variance feature(s) {constant}; drop before modelling.")

    clean = raw[feature_columns].copy()
    clean["target"] = target
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    clean_path = PROCESSED_DIR / "zas_clean.csv"
    clean.to_csv(clean_path, index=False)

    report.heading(2, "Clean output")
    report.para(
        f"Saved `data/processed/zas_clean.csv` - **{clean.shape[0]} x {clean.shape[1]}** "
        f"({len(feature_columns)} features + `target`); missing cells: {int(clean.isna().sum().sum())}."
    )
    return {"raw_shape": raw.shape, "clean_shape": clean.shape, "dropped": present_leaks}


def audit_hd(report: Report, warnings: list[str]) -> dict:
    raw = pd.read_csv(RAW_DIR / "hd_raw.csv")

    report.heading(1, "2. Heart Disease (UCI 45) - external cohort")
    report.para(
        f"Raw file: `data/raw/hd_raw.csv` - **{raw.shape[0]} rows x {raw.shape[1]} columns** "
        "(13 standard features + `num` + `site`)."
    )

    report.heading(2, "Schema, unique values, missing per column")
    schema = pd.DataFrame(
        {
            "dtype": raw.dtypes.astype(str),
            "n_unique": raw.nunique(dropna=False),
            "n_missing": raw.isna().sum(),
        }
    )
    schema.index.name = "column"
    report.table(schema, index=True)

    report.heading(2, "Disease count per site vs BRIEF.md Section 4")
    rows = []
    mismatched = []
    for site, (expected_normal, expected_disease) in HD_EXPECTED.items():
        subset = raw[raw["site"] == site]
        n = len(subset)
        normal = int((subset["num"] == 0).sum()) if n else 0
        disease = int((subset["num"] > 0).sum()) if n else 0
        matches = (
            n == expected_normal + expected_disease
            and normal == expected_normal
            and disease == expected_disease
        )
        if not matches:
            mismatched.append(site)
        rows.append(
            {
                "site": site,
                "n": n,
                "normal (0)": normal,
                "disease (1-4)": disease,
                "prevalence %": (disease / n * 100) if n else float("nan"),
                "expected normal": expected_normal,
                "expected disease": expected_disease,
                "match": "yes" if matches else "NO",
            }
        )
    extra_sites = sorted(set(raw["site"].dropna().unique()) - set(HD_EXPECTED))
    if extra_sites:
        warnings.append(f"HD: unexpected site value(s) {extra_sites}")
    report.table(pd.DataFrame(rows))
    if mismatched:
        report.para(
            f"**FLAG:** counts differ from the brief for {', '.join(mismatched)}. "
            "Do not proceed until the raw download is explained."
        )
        warnings.append(f"HD: per-site disease counts differ from the brief for {mismatched}.")
    else:
        report.para("All four sites match the brief's expected counts exactly.")

    report.heading(2, "Class balance (overall)")
    overall = pd.DataFrame(
        {
            "class": ["Normal (0)", "Disease (1-4)"],
            "n": [int((raw["num"] == 0).sum()), int((raw["num"] > 0).sum())],
        }
    )
    overall["pct"] = (overall["n"] / len(raw) * 100).round(1)
    report.table(overall)

    report.heading(2, "num distribution (0 = <50% narrowing; 1-4 = disease)")
    num_table = raw["num"].value_counts().sort_index().rename_axis("num").reset_index(name="n")
    num_table["pct"] = (num_table["n"] / len(raw) * 100).round(1)
    report.table(num_table)
    if raw["num"].isna().any():
        warnings.append(f"HD: {int(raw['num'].isna().sum())} missing target values in num.")

    feature_columns = [column for column in HD_COLUMNS if column != "num"]
    n_duplicate = int(raw.duplicated(subset=feature_columns + ["site"]).sum())
    cross_site_groups = int((raw.groupby(feature_columns, dropna=False)["site"].nunique() > 1).sum())

    report.heading(2, "Duplicates")
    report.bullets(
        [
            f"Fully duplicated rows (all {raw.shape[1]} columns): {int(raw.duplicated().sum())}",
            f"Duplicate feature rows within the same site (13 features + site): {n_duplicate}",
            f"Feature rows that appear at more than one site: {cross_site_groups}",
        ]
    )
    if n_duplicate:
        shown = ["site", "age", "sex", "trestbps", "chol", "thalach", "oldpeak", "num"]
        duplicated = raw.loc[raw.duplicated(subset=feature_columns + ["site"], keep=False), shown]
        report.para("Rows involved in within-site duplicates:")
        report.table(duplicated.sort_values(shown).reset_index(drop=True))
        warnings.append(
            f"HD: {n_duplicate} duplicate feature row(s) within a site; kept for now, "
            "run a deduplication sensitivity check in Stage 2."
        )
    if cross_site_groups:
        warnings.append(f"HD: {cross_site_groups} feature pattern(s) occur at more than one site.")

    report.heading(2, "Missing values per column")
    missing = pd.DataFrame(
        {
            "n_missing": raw[HD_COLUMNS].isna().sum(),
            "pct_missing": (raw[HD_COLUMNS].isna().mean() * 100).round(1),
        }
    ).sort_values("n_missing", ascending=False)
    missing.index.name = "column"
    report.table(missing, index=True)
    report.para(f"Total missing cells: {int(raw[HD_COLUMNS].isna().sum().sum())} / {raw.shape[0] * len(HD_COLUMNS)}.")

    sites = list(HD_EXPECTED)
    per_site_missing = pd.DataFrame(
        {site: raw.loc[raw["site"] == site, HD_COLUMNS].isna().sum() for site in sites}
    )
    per_site_missing = per_site_missing.loc[per_site_missing.sum(axis=1) > 0]
    per_site_missing.index.name = "column"
    report.para("Non-zero missing counts by site:")
    report.table(per_site_missing, index=True)

    report.heading(2, "Zero-value data-quality flags (not modified)")
    flag_rows = []
    for column in ("chol", "trestbps"):
        zeros = raw[column] == 0
        if zeros.any():
            flag_rows.append(
                {
                    "column": column,
                    "n_zero": int(zeros.sum()),
                    "pct_rows": round(float(zeros.mean() * 100), 1),
                    "by_site": str(raw.loc[zeros, "site"].value_counts().to_dict()),
                }
            )
    if flag_rows:
        report.table(pd.DataFrame(flag_rows))
        report.para(
            "A recorded `chol = 0` or `trestbps = 0` is not physiologically plausible and "
            "almost certainly means 'not recorded'. The spec only maps '?' to NaN, so these "
            "values are left unchanged here. Stage 2 preprocessing should map 0 -> missing "
            "for `chol` and `trestbps` inside the CV pipeline."
        )
        warnings.append(
            f"HD: chol == 0 in {int((raw['chol'] == 0).sum())} rows and "
            f"trestbps == 0 in {int((raw['trestbps'] == 0).sum())} rows; left unchanged, "
            "recommend 0 -> NaN in Stage 2 (documented)."
        )

    target = (raw["num"] > 0).astype(int)
    clean = raw.drop(columns=["num"]).copy()
    clean["target"] = target
    clean_path = PROCESSED_DIR / "hd_clean.csv"
    clean.to_csv(clean_path, index=False)

    report.heading(2, "Clean output")
    report.para(
        f"`num` binarised (0 -> 0, 1-4 -> 1): {int(target.sum())} disease / "
        f"{int((target == 0).sum())} normal. Saved `data/processed/hd_clean.csv` - "
        f"**{clean.shape[0]} x {clean.shape[1]}** (13 features + `site` + `target`); "
        f"missing cells: {int(clean.isna().sum().sum())}."
    )
    return {"raw_shape": raw.shape, "clean_shape": clean.shape}


def _shape_text(path: Path) -> str:
    if not path.exists():
        return "missing"
    frame = pd.read_csv(path)
    return f"{frame.shape[0]} x {frame.shape[1]}"


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    report = Report()
    warnings: list[str] = []

    report.heading(1, "Stage 1 audit - Z-Alizadeh Sani + Heart Disease")
    report.para(
        "Generated by `python -m src.audit`; the console output and this file are identical. "
        "Raw files are never modified; all cleaning goes to `data/processed/`."
    )

    report.heading(2, "Provenance")
    report.bullets(
        [
            "Z-Alizadeh Sani extension: UCI id 411, official static zip "
            "`https://archive.ics.uci.edu/static/public/411/extention+of+z+alizadeh+sani+dataset.zip`. "
            "The ucimlrepo importer for 411 is unavailable (59 blank variable names, `data_url = null`, "
            "verified 2026-12-12), so the official static file is used.",
            "Heart Disease: UCI id 45, official static zip "
            "`https://archive.ics.uci.edu/static/public/45/heart+disease.zip`, four processed site files.",
            "Labels: ZAS `target` = `Cath` (CAD = 1, Normal = 0); HD `target` = `num` > 0.",
            "Random seed: 42. This stage has no stochastic step.",
        ]
    )

    zas_meta = audit_zas(report, warnings)
    hd_meta = audit_hd(report, warnings)

    report.heading(1, "Warnings / open issues")
    if warnings:
        report.bullets(warnings)
    else:
        report.para("None.")

    report.heading(1, "Stage 1 summary")
    summary_rows = [
        {"file": "data/raw/zas_raw.csv", "shape": _shape_text(RAW_DIR / "zas_raw.csv")},
        {"file": "data/raw/hd_raw.csv", "shape": _shape_text(RAW_DIR / "hd_raw.csv")},
        {
            "file": "data/processed/zas_clean.csv",
            "shape": f"{zas_meta['clean_shape'][0]} x {zas_meta['clean_shape'][1]}",
        },
        {
            "file": "data/processed/hd_clean.csv",
            "shape": f"{hd_meta['clean_shape'][0]} x {hd_meta['clean_shape'][1]}",
        },
        {"file": "reports/audit.md", "shape": "this report"},
    ]
    report.table(pd.DataFrame(summary_rows))
    report.para(f"**Columns dropped as label leakage:** {', '.join(zas_meta['dropped'])}.")

    text = report.render()
    REPORT_PATH.write_text(text, encoding="utf-8")
    print(text)
    print(f"[report] wrote {REPORT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
