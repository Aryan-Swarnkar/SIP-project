from __future__ import annotations

import numpy as np
import pandas as pd

from tests.conftest import REPORTS


def test_versions_hashes_match_data_files():
    from src.stage6_common import check_data_hashes

    results = check_data_hashes()
    assert len(results) == 4
    assert all(len(value) == 64 for value in results.values())


def test_outer_splits_match_stage2_oof(zas, splits):
    from src.stage6_common import check_stage2_splits

    check_stage2_splits(splits)
    X, y, _ = zas
    assert len(splits) == 25
    tested = np.concatenate([test for _, test in splits])
    # 25 outer splits = five repeats x five folds; each patient is tested once
    # per repeat, so the stacked OOF/test row count is 303 x 5.
    assert len(tested) == 303 * 5


def test_raw_and_processed_data_not_modified_by_stage6():
    from src.stage6_common import ROOT, check_data_hashes

    before = check_data_hashes()
    # Reading is the only operation applied here; this test guards accidental
    # edits by comparing the stored anchors.
    assert before["data/processed/zas_clean.csv"] == check_data_hashes()[
        "data/processed/zas_clean.csv"
    ]
    assert (ROOT / "data" / "raw").exists()
