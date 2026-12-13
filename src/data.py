"""Download the two UCI datasets used in Stage 1.

WHY this file exists: every later step must be able to rebuild the exact raw
inputs. Raw files are written once and never edited; cleaning happens in
src/audit.py and is written to data/processed/.

UCI 411 note (verified 2026-12-12): `fetch_ucirepo(id=411)` raises
DatasetNotFoundError ("exists in the repository, but is not available for
import"); its metadata has 59 blank variable names and data_url = null. The
official static zip linked from the dataset page is therefore the only complete
official copy. The importer is still probed and its result printed for the
record, so this file tells the truth on every run.
"""

from __future__ import annotations

import argparse
import io
import zipfile
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"

ZAS_ZIP_URL = (
    "https://archive.ics.uci.edu/static/public/411/"
    "extention+of+z+alizadeh+sani+dataset.zip"
)
HD_ZIP_URL = "https://archive.ics.uci.edu/static/public/45/heart+disease.zip"

# The 14 attributes of the processed Heart Disease files, in file order.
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
HD_FILES = {
    "cleveland": "processed.cleveland.data",
    "hungarian": "processed.hungarian.data",
    "switzerland": "processed.switzerland.data",
    "va": "processed.va.data",
}
HD_EXPECTED_N = {"cleveland": 303, "hungarian": 294, "switzerland": 123, "va": 200}


def _get(url: str, timeout: int = 120) -> bytes:
    """Fetch a URL as bytes; fail loudly rather than saving a partial file."""
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    return response.content


def _print_inventory(frame: pd.DataFrame, label: str) -> None:
    print(f"\n{label}: {frame.shape[0]} rows x {frame.shape[1]} columns")
    inventory = pd.DataFrame(
        {
            "dtype": frame.dtypes.astype(str),
            "n_unique": frame.nunique(dropna=False),
            "n_missing": frame.isna().sum(),
        }
    )
    print(inventory.to_string())


def _probe_ucimlrepo_411() -> None:
    """Ask ucimlrepo for 411 and print the result; never crash the download."""
    try:
        from ucimlrepo import fetch_ucirepo
    except ImportError:
        print("[info] ucimlrepo is not installed; skipping the importer probe.")
        return

    try:
        zas = fetch_ucirepo(id=411)
    except Exception as exc:  # noqa: BLE001 - the point is to report any failure
        print(f"[warn] fetch_ucirepo(id=411) unavailable: {type(exc).__name__}: {exc}")
        print("[warn] falling back to the official UCI static zip (same source).")
        return

    print("[info] fetch_ucirepo(id=411) succeeded; variables:")
    print(zas.variables.to_string())
    print(
        "[info] importer shapes: "
        f"features={zas.data.features.shape}, targets={zas.data.targets.shape}"
    )
    print("[info] still using the static zip so raw matches the published 59-column sheet.")


def download_zas(force: bool = False) -> pd.DataFrame:
    """Save UCI 411 (59 columns, target Cath included) to data/raw/zas_raw.csv."""
    destination = RAW_DIR / "zas_raw.csv"
    if destination.exists() and not force:
        print(f"[skip] {destination.relative_to(ROOT)} exists; raw files are immutable.")
        return pd.read_csv(destination)

    _probe_ucimlrepo_411()

    print(f"\n[download] {ZAS_ZIP_URL}")
    payload = _get(ZAS_ZIP_URL)
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        excel_names = [name for name in archive.namelist() if name.lower().endswith(".xlsx")]
        if len(excel_names) != 1:
            raise RuntimeError(f"expected exactly one .xlsx in the UCI 411 zip, found {excel_names}")
        excel_bytes = archive.read(excel_names[0])

    # Sheet 0 is "Sheet 1 - Table 1": the 303 x 59 extension table. Sheet 1 is
    # an empty template with different columns, so selecting by index matters.
    frame = pd.read_excel(io.BytesIO(excel_bytes), sheet_name=0)

    # Fail loudly if UCI re-publishes a different table; silent schema drift
    # would invalidate the feature groups and the audit.
    if frame.shape != (303, 59):
        raise RuntimeError(f"UCI 411 changed shape: expected (303, 59), got {frame.shape}")
    for column in ("LAD", "LCX", "RCA", "Cath"):
        if column not in frame.columns:
            raise RuntimeError(f"expected label column {column!r} missing from UCI 411")

    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination, index=False)
    print(f"[saved] {destination.relative_to(ROOT)}  shape={frame.shape}")

    _print_inventory(frame, "Z-Alizadeh Sani extension (raw)")
    print("\ntarget (Cath) counts:")
    print(frame["Cath"].value_counts(dropna=False).to_string())
    return frame


def download_hd(force: bool = False) -> pd.DataFrame:
    """Save the four Heart Disease sites (14 columns + site) to hd_raw.csv."""
    destination = RAW_DIR / "hd_raw.csv"
    if destination.exists() and not force:
        print(f"[skip] {destination.relative_to(ROOT)} exists; raw files are immutable.")
        return pd.read_csv(destination)

    print(f"\n[download] {HD_ZIP_URL}")
    try:
        payload = _get(HD_ZIP_URL)
    except Exception as exc:  # noqa: BLE001 - network failures must be reported
        print(f"[warn] Heart Disease zip failed: {type(exc).__name__}: {exc}")
        print("[warn] trying fetch_ucirepo(id=45) instead (Cleveland only).")
        return _download_hd_fallback()

    frames = []
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        for site, filename in HD_FILES.items():
            if filename not in archive.namelist():
                raise RuntimeError(f"{filename} missing from the Heart Disease zip")
            text = archive.read(filename).decode("utf-8")
            # '?' is the raw missing marker; keep everything else exactly as shipped.
            site_frame = pd.read_csv(
                io.StringIO(text),
                header=None,
                names=HD_COLUMNS,
                na_values="?",
                skipinitialspace=True,
            )
            if site_frame.shape[1] != len(HD_COLUMNS):
                raise RuntimeError(f"{filename}: expected {len(HD_COLUMNS)} columns, got {site_frame.shape[1]}")
            site_frame["site"] = site
            frames.append(site_frame)

    frame = pd.concat(frames, ignore_index=True)

    expected_total = sum(HD_EXPECTED_N.values())
    if len(frame) != expected_total:
        raise RuntimeError(f"Heart Disease row count changed: expected {expected_total}, got {len(frame)}")
    actual_counts = frame.groupby("site").size().to_dict()
    if actual_counts != HD_EXPECTED_N:
        raise RuntimeError(f"Heart Disease site counts changed: expected {HD_EXPECTED_N}, got {actual_counts}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination, index=False)
    print(f"[saved] {destination.relative_to(ROOT)}  shape={frame.shape}")

    _print_inventory(frame, "Heart Disease (raw, 4 sites)")
    print("\nrows per site:")
    print(frame.groupby("site").size().to_string())
    print("\nnum (0 = normal, 1-4 = disease) per site:")
    print(pd.crosstab(frame["site"], frame["num"]).to_string())
    return frame


def _download_hd_fallback() -> pd.DataFrame:
    """Cleveland-only fallback when the zip URL is unreachable.

    ucimlrepo id=45 ships only the Cleveland table, so this fallback cannot
    support cross-site validation. It warns loudly and still records the data
    so the audit can flag the missing sites instead of failing silently.
    """
    from ucimlrepo import fetch_ucirepo

    dataset = fetch_ucirepo(id=45)
    features = dataset.data.features.copy()
    targets = dataset.data.targets.copy()
    if targets.shape[1] != 1:
        raise RuntimeError(f"expected one target column, got {list(targets.columns)}")

    target_name = targets.columns[0]
    frame = pd.concat([features, targets[[target_name]]], axis=1)
    if target_name != "num":
        frame = frame.rename(columns={target_name: "num"})
    frame["site"] = "cleveland"

    print(
        "[warn] FALLBACK USED: ucimlrepo id=45 contains Cleveland only. "
        "Hungarian/Switzerland/VA are MISSING; cross-site validation is blocked."
    )
    print(f"[warn] fallback shape={frame.shape}")
    destination = RAW_DIR / "hd_raw.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination, index=False)
    print(f"[saved] {destination.relative_to(ROOT)}  shape={frame.shape}")
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Stage 1 UCI datasets.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="overwrite existing raw files (do not use casually: raw must stay immutable)",
    )
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    download_zas(force=args.force)
    download_hd(force=args.force)


if __name__ == "__main__":
    main()
