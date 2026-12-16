"""Build the row-level SHAP cache used by Stage 6a and Stage 6c."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.cv import SEED
from src.stage5b import _fit_and_explain
from src.stage6_common import (
    REPORTS,
    check_data_hashes,
    ensure_dirs,
    load_zas,
    outer_splits,
    set_d_columns,
    write_csv,
)

CACHE_PATH = REPORTS / "stage6_shap_values.csv"
FOLDS_PATH = REPORTS / "stage6_shap_folds.csv"


def build_cache(force: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    ensure_dirs()
    if CACHE_PATH.exists() and FOLDS_PATH.exists() and not force:
        values = pd.read_csv(CACHE_PATH)
        folds = pd.read_csv(FOLDS_PATH)
        print(f"[cache] using {CACHE_PATH.relative_to(REPORTS.parent)} ({len(values)} rows)")
        return values, folds

    check_data_hashes()
    X, y, _ = load_zas()
    features = set_d_columns()
    # ColumnDropper removes Exertional CP inside every pipeline.
    effective = [column for column in features if column != "Exertional CP"]
    splits = outer_splits(X, y)
    values_frames: list[pd.DataFrame] = []
    fold_records: list[dict] = []
    started = time.perf_counter()

    for split_index, (train_index, test_index) in enumerate(splits):
        repeat = split_index // 5
        fold = split_index % 5
        # Match the Stage 5a deployed model exactly: grid search on the 75%
        # fit rows, then explain the outer test rows.  Stage 5b's published
        # run used the whole outer-training fold; this cache must instead be
        # consistent with the risks shown in Stage 6a.
        fit_index, _calibration_index = train_test_split(
            train_index,
            test_size=0.25,
            stratify=y.iloc[train_index],
            random_state=SEED + split_index,
        )
        X_fit = X.iloc[fit_index]
        y_fit = y.iloc[fit_index]
        X_test = X.iloc[test_index]
        for model_name in ("logreg", "random_forest"):
            result = _fit_and_explain(
                X_fit, y_fit, X_test, model_name, effective
            )
            frame = pd.DataFrame(result["aggregated"], columns=effective)
            frame.insert(0, "row_id", X.index[test_index].to_numpy())
            frame.insert(1, "repeat", repeat)
            frame.insert(2, "fold", fold)
            frame.insert(3, "model", model_name)
            frame["base_value"] = result["base_value"]
            frame["model_probability"] = result["model_probability"]
            values_frames.append(frame)
            fold_records.append(
                {
                    "split_index": split_index,
                    "repeat": repeat,
                    "fold": fold,
                    "model": model_name,
                    "best_params": json.dumps(result["best_params"], sort_keys=True),
                    "max_additivity_gap": result["max_gap"],
                    "n_train": len(fit_index),
                    "n_test": len(test_index),
                }
            )
        if (split_index + 1) % 5 == 0:
            print(
                f"[shap] repeat {repeat + 1}/5 complete "
                f"({time.perf_counter() - started:.1f}s)",
                flush=True,
            )

    values = pd.concat(values_frames, ignore_index=True)
    folds = pd.DataFrame(fold_records)
    write_csv(values, CACHE_PATH)
    write_csv(folds, FOLDS_PATH)
    print(f"[saved] {CACHE_PATH.relative_to(REPORTS.parent)} ({len(values)} rows)")
    print(f"[saved] {FOLDS_PATH.relative_to(REPORTS.parent)} ({len(folds)} rows)")
    return values, folds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    build_cache(force=args.force)


if __name__ == "__main__":
    main()
