from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from curbstone.pipeline import analyse
from curbstone.schema import INDICATORS
from curbstone.score import mcd_scores, rank_order


def _toy(seed: int = 0, n: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, len(INDICATORS)))
    x[:3, 0] += 12.0
    return pd.DataFrame(x, columns=INDICATORS, index=[f"INT-{i:03d}" for i in range(n)])


def test_outliers_get_the_largest_distances():
    scores = mcd_scores(_toy())
    top = scores.distance.sort_values(ascending=False).index[:3]
    assert set(top) == {"INT-000", "INT-001", "INT-002"}


def test_scores_are_reproducible():
    a, b = mcd_scores(_toy()), mcd_scores(_toy())
    pd.testing.assert_series_equal(a.distance, b.distance)
    pd.testing.assert_frame_equal(a.contributions, b.contributions)


def test_contribution_is_the_distance_added_by_the_indicator():
    z = _toy()
    scores = mcd_scores(z)
    row = z.index[0]
    keep = [i for i in range(len(INDICATORS)) if i != 0]
    sub = z.iloc[:, keep]
    from sklearn.covariance import MinCovDet

    full = MinCovDet(random_state=0).fit(z.to_numpy())
    cov = full.covariance_[np.ix_(keep, keep)]
    centred = sub.loc[row].to_numpy() - full.location_[keep]
    d2_without = centred @ np.linalg.inv(cov) @ centred
    d2_full = scores.distance.loc[row] ** 2
    assert d2_full - d2_without == pytest.approx(
        scores.contributions.loc[row, "median_duration"], rel=1e-4
    )
    assert (scores.contributions.to_numpy() >= 0).all()


def test_rank_order_breaks_ties_by_interviewer_id():
    d = pd.Series([3.0, 5.0, 5.0, 1.0], index=["INT-004", "INT-009", "INT-002", "INT-001"])
    assert list(rank_order(d)) == ["INT-002", "INT-009", "INT-004", "INT-001"]


def test_ranking_is_sorted_by_distance_then_id(analysis4):
    r = analysis4.ranking
    keys = list(zip(-r["distance"], r["interviewer_id"], strict=True))
    assert keys == sorted(keys)
    assert list(r["rank"]) == list(range(1, 121))


def test_ranking_is_identical_across_two_runs(dataset4, analysis4):
    again = analyse(dataset4[0])
    pd.testing.assert_frame_equal(analysis4.ranking, again.ranking)
