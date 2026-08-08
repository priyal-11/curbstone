"""Robust Mahalanobis distance (Minimum Covariance Determinant) with per-indicator contributions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.covariance import MinCovDet

from .schema import INDICATORS

RANDOM_STATE = 0
DISTANCE_DECIMALS = 6


@dataclass(frozen=True)
class Scores:
    distance: pd.Series  # robust Mahalanobis distance per interviewer
    contributions: pd.DataFrame  # conditional squared contribution of each indicator


def mcd_scores(z: pd.DataFrame, random_state: int = RANDOM_STATE) -> Scores:
    """Fit an MCD to the standardised indicators and score every interviewer.

    contribution_i = d^2(all indicators) - d^2(all but i) = (P z)_i^2 / P_ii, where P is the MCD
    precision matrix and z the centred row. It is the extra distance indicator i adds given the
    others, so a correlated pair does not double count, and it is never negative.
    """
    x = z[INDICATORS].to_numpy(dtype=float)
    mcd = MinCovDet(random_state=random_state).fit(x)
    centred = x - mcd.location_
    precision = mcd.precision_
    d2 = np.einsum("ij,jk,ik->i", centred, precision, centred)
    w = centred @ precision
    contrib = w**2 / np.diag(precision)
    distance = pd.Series(np.sqrt(np.maximum(d2, 0.0)), index=z.index, name="distance")
    return Scores(
        distance=distance.round(DISTANCE_DECIMALS),
        contributions=pd.DataFrame(contrib, index=z.index, columns=INDICATORS),
    )


def rank_order(distance: pd.Series) -> pd.Index:
    """Index sorted by distance descending, ties broken by interviewer_id ascending."""
    frame = pd.DataFrame({"d": distance.to_numpy(), "id": distance.index.to_numpy()})
    frame = frame.sort_values(["d", "id"], ascending=[False, True], kind="stable")
    return pd.Index(frame["id"].to_numpy())
