from __future__ import annotations

import numpy as np
import pandas as pd

from curbstone.generator import generate
from curbstone.indicators import parse_ages, whipple_index
from curbstone.io import load_interviews, load_truth, write_dataset
from curbstone.schema import COLUMNS, ITEMS


def _minutes(df: pd.DataFrame) -> pd.Series:
    return (pd.to_datetime(df["end"]) - pd.to_datetime(df["start"])).dt.total_seconds() / 60


def test_shape_regions_and_items(dataset4):
    df, truth = dataset4
    assert list(df.columns) == COLUMNS
    assert len(df) == 6000
    assert len(ITEMS) == 40
    assert df["interviewer_id"].nunique() == 120
    per_region = df.groupby("region")["interviewer_id"].nunique()
    assert len(per_region) == 6 and (per_region == 20).all()
    assert truth.rural_regions == ["Upland", "Savanna"]
    sizes = df.groupby("interviewer_id").size()
    assert sizes.min() >= 40 and sizes.max() <= 60
    assert df["interview_id"].is_unique


def test_planted_fabricators(dataset4):
    _, truth = dataset4
    styles = sorted(truth.fabricators.values())
    assert styles == ["copier"] * 3 + ["smoother"] * 2 + ["speeder"] * 3
    rural = [i for i in truth.fabricators if truth.interviewer_region[i] in truth.rural_regions]
    assert len(rural) == 2


def test_generation_is_deterministic_and_seed_dependent(dataset4):
    again, truth_again = generate(4)
    pd.testing.assert_frame_equal(dataset4[0], again)
    assert truth_again.fabricators == dataset4[1].fabricators
    other, _ = generate(5)
    assert not other["start"].equals(dataset4[0]["start"])


def test_rural_interviews_are_about_a_quarter_shorter(dataset4):
    df, truth = dataset4
    honest = df[~df["interviewer_id"].isin(truth.fabricators)]
    minutes = _minutes(honest)
    rural = honest["region"].isin(truth.rural_regions)
    ratio = minutes[rural].median() / minutes[~rural].median()
    assert 0.68 < ratio < 0.82


def test_speeders_median_is_nine_minutes_with_eighty_percent_skips(dataset4):
    df, truth = dataset4
    for iid, style in truth.fabricators.items():
        if style != "speeder":
            continue
        mine = df[df["interviewer_id"] == iid]
        assert abs(_minutes(mine).median() - 9.0) < 1.0
        assert abs((mine["no_child_u5"] == 1).mean() - 0.8) < 0.15


def test_honest_baseline_skip_share_is_about_forty_five_percent(dataset4):
    df, truth = dataset4
    honest = df[~df["interviewer_id"].isin(truth.fabricators)]
    assert abs((honest["no_child_u5"] == 1).mean() - 0.45) < 0.03


def test_whipple_is_mild_for_honest_and_high_for_smoothers(dataset4):
    df, truth = dataset4

    def whipple(block):
        return whipple_index([a for text in block["ages"] for a in parse_ages(text)])

    honest = df[~df["interviewer_id"].isin(truth.fabricators)]
    assert 100 < whipple(honest) < 125
    for iid, style in truth.fabricators.items():
        if style == "smoother":
            assert 220 < whipple(df[df["interviewer_id"] == iid]) < 290


def test_child_module_is_skipped_exactly_when_the_trigger_fires(dataset4):
    df, _ = dataset4
    skipped = df["c01"].isna()
    assert (skipped == (df["no_child_u5"] == 1)).all()


def test_dataset_roundtrips_through_csv(tmp_path, dataset4):
    df, truth = dataset4
    write_dataset(tmp_path, df, truth)
    back = load_interviews(tmp_path)
    assert list(back.columns) == COLUMNS
    np.testing.assert_allclose(
        back[ITEMS].to_numpy(dtype=float), df[ITEMS].to_numpy(dtype=float), equal_nan=True
    )
    assert back["ages"].tolist() == df["ages"].tolist()
    assert load_truth(tmp_path).fabricators == truth.fabricators
    assert load_truth(tmp_path / "missing") is None
