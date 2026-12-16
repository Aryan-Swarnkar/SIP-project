from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

REPORTS = ROOT / "reports"
CONFIGS = ROOT / "configs"
SITE = ROOT / "site"


class LeakageDetected(RuntimeError):
    pass


class LeakGuard(Pipeline):
    """Pipeline that raises if any forbidden row index enters fit()."""

    def __init__(self, steps, forbidden=None, memory=None, verbose=False):
        super().__init__(steps=steps, memory=memory, verbose=verbose)
        self.forbidden = forbidden

    def fit(self, X, y=None, **fit_params):
        if self.forbidden is not None and len(X):
            overlap = set(X.index) & set(self.forbidden)
            if overlap:
                raise LeakageDetected(
                    f"{len(overlap)} forbidden row(s) entered fit(), e.g. {sorted(overlap)[:3]}"
                )
        return super().fit(X, y, **fit_params)


@pytest.fixture(scope="session")
def zas():
    from src.stage6_common import load_zas

    return load_zas()


@pytest.fixture(scope="session")
def hd():
    from src.stage6_common import load_hd

    return load_hd()


@pytest.fixture(scope="session")
def splits(zas):
    X, y, _ = zas
    from src.stage6_common import outer_splits

    return outer_splits(X, y)
