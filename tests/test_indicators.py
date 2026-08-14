from __future__ import annotations

import numpy as np
import pytest
from fixtures import frame, interview

from curbstone.indicators import (
    build_kernels,
    interviewer_indicators,
    is_rounded_income,
    is_straightlined,
    parse_ages,
    whipple_index,
)


def test_whipple_uniform_ages_is_100():
    assert whipple_index(range(23, 63)) == pytest.approx(100.0)


def test_whipple_only_multiples_of_five_is_500():
    assert whipple_index(range(25, 61, 5)) == pytest.approx(500.0)


def test_whipple_hand_fixture():
    # In range: 25, 30, 31, 40, 44, 51, 55, 60, 62, 29 -> 10 ages, 5 of them end in 0 or 5.
    # Whipple = 100 * 5 / (10 / 5) = 250. Ages 10, 70 and 22 are outside 23-62.
    ages = [25, 30, 31, 40, 44, 51, 55, 60, 62, 29, 10, 70, 22]
    assert whipple_index(ages) == pytest.approx(250.0)


def test_whipple_without_ages_in_range_is_nan():
    assert np.isnan(whipple_index([3, 70]))


def test_straightlining_detection():
    assert is_straightlined([3] * 10)
    assert not is_straightlined([3] * 9 + [4])
    assert not is_straightlined([3] * 9 + [np.nan])


def test_income_rounding_detection():
    assert is_rounded_income(120000)
    assert is_rounded_income(1000)
    assert not is_rounded_income(120500)
    assert not is_rounded_income(0)


def test_parse_ages():
    assert parse_ages("30;28;4") == [30, 28, 4]
    assert parse_ages("") == []


@pytest.fixture
def five_interviews():
    rows = [
        interview(1, likert=[3] * 10, income=120000, minutes=10, lat=10.0, lon=20.0, trigger=1),
        interview(2, likert=[2] * 10, income=95500, minutes=50, lat=10.0001, lon=20.0, trigger=1),
        interview(
            3, likert=[1, 2, 3, 4, 5, 1, 2, 3, 4, 5], income=87500, minutes=70, lat=11, lon=21
        ),
        interview(4, income=250000, minutes=44, start="2026-03-03 22:30:00", lat=12, lon=22),
        interview(5, income=43210, minutes=30, start="2026-03-04 05:00:00", lat=13, lon=23),
    ]
    return frame(rows)


def test_hand_computed_indicators_on_five_interviews(five_interviews):
    ind = interviewer_indicators(build_kernels(five_interviews)).loc["INT-001"]
    assert ind["straightlining"] == pytest.approx(2 / 5)
    assert ind["income_round"] == pytest.approx(2 / 5)
    assert ind["median_duration"] == pytest.approx(44.0)
    assert ind["short_share"] == pytest.approx(1 / 5)
    assert ind["skip_share"] == pytest.approx(2 / 5)
    assert ind["off_hours"] == pytest.approx(2 / 5)
    # Interviews 1 and 2 are 11 m apart; the others are kilometres away.
    assert ind["gps_concentration"] == pytest.approx(2 / 5)


def test_whipple_indicator_pools_ages_over_interviews():
    rows = [interview(1, ages="25;30;3"), interview(2, ages="31;33;41")]
    ind = interviewer_indicators(build_kernels(frame(rows))).loc["INT-001"]
    # 5 ages in range, 2 heaped: 100 * 2 / (5 / 5) = 200.
    assert ind["whipple"] == pytest.approx(200.0)


def test_whipple_indicator_is_neutral_when_no_age_is_in_range():
    rows = [interview(1, ages="3;70"), interview(2, ages="")]
    ind = interviewer_indicators(build_kernels(frame(rows))).loc["INT-001"]
    # whipple_index is nan for the same ages; the indicator scores such an interviewer as 100.0.
    assert np.isnan(whipple_index([3, 70]))
    assert ind["whipple"] == pytest.approx(100.0)


def test_asset_variance_is_mean_item_variance():
    same = [1, 0] * 6
    rows = [interview(n, assets=same) for n in range(1, 5)]
    ind = interviewer_indicators(build_kernels(frame(rows))).loc["INT-001"]
    assert ind["asset_variance"] == pytest.approx(0.0)
    half = [interview(1, assets=[1] * 12), interview(2, assets=[0] * 12)]
    ind = interviewer_indicators(build_kernels(frame(half))).loc["INT-001"]
    assert ind["asset_variance"] == pytest.approx(0.25)


def test_max_similarity_of_identical_questionnaires_is_one():
    rows = [interview(1), interview(1)]
    rows[1]["interview_id"] = "HH-00002"
    ind = interviewer_indicators(build_kernels(frame(rows))).loc["INT-001"]
    assert ind["max_similarity"] == pytest.approx(1.0)


def test_indicator_table_has_one_row_per_interviewer_and_region(dataset4, analysis4):
    df, _ = dataset4
    assert len(analysis4.indicators) == df["interviewer_id"].nunique() == 120
    assert analysis4.indicators["region"].nunique() == 6
