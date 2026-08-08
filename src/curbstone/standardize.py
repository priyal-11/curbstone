"""Robust z-scores: median and MAD x 1.4826, within region or pooled."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import median_abs_deviation

from .schema import INDICATORS, MAD_SCALE

_EPS = 1e-12
_MEAN_AD_TO_SIGMA = 1.2533  # sqrt(pi / 2)


def robust_z(values: np.ndarray) -> np.ndarray:
    """(x - median) / (1.4826 * MAD).

    When more than half the values are identical the MAD is zero; the scale then falls back to
    the mean absolute deviation, and to 1 for a constant column, so the median stays at 0.
    """
    values = np.asarray(values, dtype=float)
    centre = float(np.median(values))
    scale = MAD_SCALE * float(median_abs_deviation(values))
    if scale < _EPS:
        scale = _MEAN_AD_TO_SIGMA * float(np.mean(np.abs(values - centre)))
    if scale < _EPS:
        scale = 1.0
    return (values - centre) / scale


def standardize(indicators: pd.DataFrame, by_region: bool = True) -> pd.DataFrame:
    """Robust z-scores of every indicator; `indicators` has a `region` column."""
    z = pd.DataFrame(index=indicators.index, columns=INDICATORS, dtype=float)
    groups = indicators.groupby("region", sort=True) if by_region else [("all", indicators)]
    for _, block in groups:
        for name in INDICATORS:
            z.loc[block.index, name] = robust_z(block[name].to_numpy())
    return z
