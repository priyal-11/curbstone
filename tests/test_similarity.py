from __future__ import annotations

import numpy as np
import pytest
from fixtures import frame, interview

from curbstone.generator import generate
from curbstone.pipeline import analyse
from curbstone.schema import CHILD, ITEMS, TRIGGER
from curbstone.similarity import item_codes, match_counts, near_duplicate_pairs, similarity_matrix


def test_identical_questionnaires_have_similarity_one():
    rows = [interview(1), interview(1)]
    rows[1]["interview_id"] = "HH-00002"
    sim = similarity_matrix(item_codes(frame(rows)))
    assert sim[0, 1] == pytest.approx(1.0)
    assert sim[0, 0] == -1.0


def test_skipped_items_are_excluded_from_both_counts():
    rows = [interview(1, trigger=1), interview(2, trigger=1)]
    df = frame(rows)
    matches, compared = match_counts(item_codes(df))
    assert (df[CHILD].isna()).all().all()
    assert compared[0, 1] == len(ITEMS) - len(CHILD)
    assert matches[0, 1] <= compared[0, 1]


def test_pair_at_exactly_ninety_percent_is_reported():
    a, b = interview(1), interview(2)
    df = frame([a, b])
    df.loc[1, ITEMS] = df.loc[0, ITEMS].to_numpy()
    for name in ITEMS[:4]:  # 4 of 40 differ -> 36/40 = 0.9
        df.loc[1, name] = df.loc[0, name] + 1
    pairs = near_duplicate_pairs(df)
    assert len(pairs) == 1
    assert pairs.loc[0, "similarity"] == pytest.approx(0.9)
    df.loc[1, ITEMS[4]] = df.loc[0, ITEMS[4]] + 1  # 35/40 is below the threshold
    assert near_duplicate_pairs(df).empty


def test_pairs_are_only_found_within_an_interviewer():
    a = interview(1, interviewer="INT-001")
    b = interview(2, interviewer="INT-002")
    df = frame([a, b])
    df.loc[1, ITEMS] = df.loc[0, ITEMS].to_numpy()
    assert near_duplicate_pairs(df).empty


def test_trigger_difference_changes_comparable_items():
    df = frame([interview(1, trigger=1), interview(2, trigger=0)])
    _, compared = match_counts(item_codes(df))
    assert compared[0, 1] == len(ITEMS) - len(CHILD)
    assert TRIGGER in ITEMS


def test_every_planted_copy_pair_is_found(seeds_1_to_5):
    for seed in range(1, 6):
        df, truth = generate(seed)
        found = {(r.interview_a, r.interview_b) for r in near_duplicate_pairs(df).itertuples()}
        planted = {tuple(p) for p in truth.copy_pairs}
        assert len(planted) >= 55
        assert planted <= found


def test_no_pair_between_honest_interviewers_reaches_ninety_percent(dataset4):
    df, truth = dataset4
    pairs = near_duplicate_pairs(df)
    honest = pairs[~pairs["interviewer_id"].isin(truth.fabricators)]
    assert honest.empty
    # The honest maximum is far below the threshold, not just under it.
    ind = analyse(df).indicators
    assert ind.loc[~ind.index.isin(truth.fabricators), "max_similarity"].max() < 0.85
    assert np.isfinite(ind["max_similarity"]).all()
