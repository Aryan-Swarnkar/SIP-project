"""Write reports/versions.txt: exact environment + raw file checksums.

WHY: "fixed seed" is meaningless without the library versions that produced a
result. This file is the reproducibility anchor for every later stage.
"""

from __future__ import annotations

import csv
import hashlib
import platform
import sys
from datetime import datetime
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = ROOT / "reports"
OUTPUT = REPORTS_DIR / "versions.txt"

RANDOM_SEED = 42
PACKAGES = [
    "ucimlrepo",
    "pandas",
    "numpy",
    "scikit-learn",
    "imbalanced-learn",
    "xgboost",
    "shap",
    "matplotlib",
    "PyYAML",
    "requests",
    "openpyxl",
]
DATA_FILES = [
    ROOT / "data" / "raw" / "zas_raw.csv",
    ROOT / "data" / "raw" / "hd_raw.csv",
    ROOT / "data" / "processed" / "zas_clean.csv",
    ROOT / "data" / "processed" / "hd_clean.csv",
]


def _version(distribution: str) -> str:
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return "NOT INSTALLED"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _shape(path: Path) -> tuple[int, int]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        rows = sum(1 for _ in reader)
    return rows, len(header)


def build_text() -> str:
    lines = [
        "Stage 1 environment",
        f"captured_at: {datetime.now().astimezone().isoformat(timespec='seconds')}",
        f"random_seed: {RANDOM_SEED}",
        f"python: {platform.python_version()} ({sys.executable})",
        f"platform: {platform.platform()}",
        "",
        "packages:",
    ]
    for package in PACKAGES:
        lines.append(f"  {package}: {_version(package)}")

    lines += ["", "data files (sha256 is over the bytes on disk):"]
    any_file = False
    for path in DATA_FILES:
        if not path.exists():
            continue
        any_file = True
        rows, columns = _shape(path)
        lines.append(
            f"  {path.relative_to(ROOT)}: sha256={_sha256(path)} "
            f"bytes={path.stat().st_size} shape={rows}x{columns}"
        )
    if not any_file:
        lines.append("  (no data files yet)")
    return "\n".join(lines) + "\n"


def write_versions(verbose: bool = True) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    text = build_text()
    OUTPUT.write_text(text, encoding="utf-8")
    if verbose:
        print(text, end="")
        print(f"\n[saved] {OUTPUT.relative_to(ROOT)}")
    return OUTPUT


if __name__ == "__main__":
    write_versions()
