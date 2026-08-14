from __future__ import annotations

import numpy as np
import pytest

from curbstone.indicators import build_kernels
from curbstone.permutation import permutation_pvalues
from curbstone.schema import INDICATORS


@pytest.fixture(scope="session")
def pvalues4(analysis4):
    return permutation_pvalues(analysis4.kernels, seed=0)


def test_same_seed_gives_identical_pvalues(analysis4, pvalues4):
    again = permutation_pvalues(analysis4.kernels, seed=0, regions=["Metro"])
    metro = pvalues4.loc[again.index]
    np.testing.assert_array_equal(metro.to_numpy(), again.to_numpy())


def test_different_seed_changes_pvalues(analysis4):
    a = permutation_pvalues(analysis4.kernels, seed=0, regions=["Metro"], n_perm=100)
    b = permutation_pvalues(analysis4.kernels, seed=1, regions=["Metro"], n_perm=100)
    assert not np.array_equal(a.to_numpy(), b.to_numpy())


def test_each_speeders_duration_pvalue_is_below_one_percent(dataset4, pvalues4):
    _, truth = dataset4
    speeders = [i for i, s in truth.fabricators.items() if s == "speeder"]
    assert len(speeders) == 3
    for iid in speeders:
        assert pvalues4.loc[iid, "median_duration"] < 0.01


def test_pvalues_are_valid_probabilities(pvalues4):
    assert list(pvalues4.columns) == INDICATORS
    assert len(pvalues4) == 120
    assert pvalues4.to_numpy().min() > 0.0
    assert pvalues4.to_numpy().max() <= 1.0


def test_smoothers_are_flagged_on_their_own_indicators(dataset4, pvalues4):
    _, truth = dataset4
    for iid, style in truth.fabricators.items():
        if style == "smoother":
            assert pvalues4.loc[iid, "whipple"] < 0.01
            assert pvalues4.loc[iid, "income_round"] < 0.01
            assert pvalues4.loc[iid, "asset_variance"] < 0.01


def test_honest_interviewers_rarely_reach_one_percent_on_duration(dataset4, pvalues4):
    _, truth = dataset4
    honest = ~pvalues4.index.isin(truth.fabricators)
    assert (pvalues4.loc[honest, "median_duration"] < 0.01).mean() < 0.1


def test_null_groups_keep_the_observed_group_sizes(analysis4):
    kernel = analysis4.kernels[0]
    rng = np.random.default_rng(1)
    groups = kernel.groups(rng.permutation(kernel.n_interviews))
    assert [len(g) for g in groups] == list(kernel.sizes)
    assert sorted(np.concatenate(groups)) == list(range(kernel.n_interviews))


def test_kernels_cover_every_region_once(dataset4):
    kernels = build_kernels(dataset4[0])
    assert [k.region for k in kernels] == sorted(k.region for k in kernels)
    assert sum(k.n_interviews for k in kernels) == 6000
