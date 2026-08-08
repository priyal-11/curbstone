from __future__ import annotations

import pytest

from curbstone.generator import generate
from curbstone.pipeline import analyse


@pytest.fixture(scope="session")
def dataset4():
    return generate(4)


@pytest.fixture(scope="session")
def analysis4(dataset4):
    return analyse(dataset4[0])


@pytest.fixture(scope="session")
def pooled4(dataset4):
    return analyse(dataset4[0], region_standardize=False)


@pytest.fixture(scope="session")
def seeds_1_to_5():
    """(truth, within-region analysis) for seeds 1-5."""
    out = []
    for seed in range(1, 6):
        df, truth = generate(seed)
        out.append((truth, analyse(df)))
    return out
