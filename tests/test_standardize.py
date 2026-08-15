from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from curbstone.schema import INDICATORS
from curbstone.standardize import robust_z, standardize


def test_robust_z_uses_median_and_scaled_mad():
    values = np.array([1.0, 2.0, 3.0, 4.0, 100.0])
    # median 3, MAD 1 -> scale 1.4826; the outlier does not move the scale.
    z = robust_z(values)
    assert z[2] == pytest.approx(0.0)
    assert z[4] == pytest.approx(97.0 / 1.4826, rel=1e-9)
    assert z[0] == pytest.approx(-2.0 / 1.4826, rel=1e-9)


def test_constant_column_standardises_to_zero():
    assert np.all(robust_z(np.full(7, 0.25)) == 0.0)


def test_zero_mad_falls_back_to_mean_absolute_deviation():
    values = np.array([0.0, 0.0, 0.0, 0.0, 1.0])
    z = robust_z(values)
    assert np.median(z) == 0.0
    assert z[4] == pytest.approx(1.0 / (1.2533 * 0.2))


def test_region_medians_are_zero_for_every_indicator(analysis4):
    medians = analysis4.z.groupby(analysis4.indicators["region"]).median()
    assert np.abs(medians.to_numpy()).max() < 1e-9
    assert list(medians.columns) == INDICATORS


def test_pooled_standardisation_centres_the_whole_population(pooled4):
    assert np.abs(pooled4.z.median().to_numpy()).max() < 1e-9
    # Within a rural region the pooled median is not zero: the shift is left in the scores.
    rural = pooled4.indicators["region"] == "Savanna"
    assert abs(pooled4.z.loc[rural, "median_duration"].median()) > 0.5


def test_standardisation_is_unaffected_by_other_regions():
    rng = np.random.default_rng(0)
    a = pd.DataFrame({"region": "A", **{n: rng.normal(5, 1, 20) for n in INDICATORS}})
    b = pd.DataFrame({"region": "B", **{n: rng.normal(500, 90, 20) for n in INDICATORS}})
    both = pd.concat([a, b], ignore_index=True)
    z_both = standardize(both).iloc[:20]
    z_alone = standardize(a)
    np.testing.assert_allclose(z_both.to_numpy(), z_alone.to_numpy())
