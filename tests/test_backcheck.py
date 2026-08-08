from __future__ import annotations

import numpy as np
import pytest

from curbstone.backcheck import backcheck_list, interview_evidence, interviews_to_revisit
from curbstone.evaluation import Quality, evaluate
from curbstone.generator import STYLE_INDICATORS, generate
from curbstone.pipeline import analyse, top_indicators
from curbstone.schema import INDICATORS, SUSPICIOUS_DIRECTION
from curbstone.score import rank_order

BUDGET = 12


def test_backcheck_list_holds_all_eight_fabricators(dataset4, analysis4):
    _, truth = dataset4
    quality = evaluate(analysis4.ranking, truth, BUDGET)
    assert quality.planted == 8
    assert quality.found == 8


def test_mean_recall_over_seeds_one_to_five_is_one(seeds_1_to_5):
    qualities = [evaluate(a.ranking, t, BUDGET) for t, a in seeds_1_to_5]
    assert np.mean([q.recall for q in qualities]) == pytest.approx(1.0)
    assert np.mean([q.honest_rural for q in qualities]) == pytest.approx(0.8)


def test_pooled_scoring_sends_honest_rural_interviewers_to_the_list(dataset4, pooled4):
    _, truth = dataset4
    assert evaluate(pooled4.ranking, truth, BUDGET).honest_rural == 4


def test_region_standardisation_keeps_honest_rural_interviewers_out(dataset4, analysis4):
    _, truth = dataset4
    assert evaluate(analysis4.ranking, truth, BUDGET).honest_rural == 1


def test_standardisation_beats_pooled_on_honest_rural_over_seeds(seeds_1_to_5):
    within, pooled = [], []
    for truth, analysis in seeds_1_to_5:
        df, _ = generate(truth.seed)
        within.append(evaluate(analysis.ranking, truth, BUDGET).honest_rural)
        pooled.append(evaluate(analyse(df, False).ranking, truth, BUDGET).honest_rural)
    assert np.mean(within) < np.mean(pooled) - 1.5


def test_every_fabricator_has_a_style_indicator_in_its_top_two(dataset4, analysis4):
    _, truth = dataset4
    for iid, style in truth.fabricators.items():
        contrib = analysis4.flagged.loc[iid]
        order = sorted(range(len(INDICATORS)), key=lambda i: (-contrib.iloc[i], i))
        top_two = {INDICATORS[i] for i in order[:2]}
        assert top_two & set(STYLE_INDICATORS[style]), (iid, style, top_two)


def test_ranking_rows_name_the_top_two_indicators(analysis4):
    row = analysis4.ranking.iloc[0]
    contrib = analysis4.flagged.loc[row["interviewer_id"]]
    assert (
        contrib[row["top1"]]
        >= contrib[row["top2"]]
        >= contrib.drop([row["top1"], row["top2"]]).max()
    )


def test_named_indicators_are_on_the_suspicious_side(analysis4):
    for row in analysis4.ranking.itertuples():
        for name in (row.top1, row.top2):
            if name == "-":
                continue
            z = analysis4.z.loc[row.interviewer_id, name]
            assert (z < 0) if SUSPICIOUS_DIRECTION[name] == "low" else (z > 0), (row, name)


def test_benign_side_indicator_has_zero_flagged_contribution_and_no_revisit_weight(analysis4):
    iid = "INT-047"
    assert analysis4.z.loc[iid, "straightlining"] < 0
    assert analysis4.scores.contributions.loc[iid, "straightlining"] > 0
    assert analysis4.flagged.loc[iid, "straightlining"] == 0.0
    assert "straightlining" not in top_indicators(analysis4.flagged.loc[iid], 10)


def test_backcheck_list_has_budget_rows_and_three_interviews_each(analysis4):
    listing = backcheck_list(analysis4, BUDGET)
    assert len(listing) == BUDGET
    assert list(listing["interviewer_id"]) == list(analysis4.ranking["interviewer_id"][:BUDGET])
    assert all(len(r) == 3 and len(set(r)) == 3 for r in listing["revisit"])


def test_revisit_interviews_belong_to_the_interviewer(dataset4, analysis4):
    df, _ = dataset4
    for iid in analysis4.ranking["interviewer_id"][:BUDGET]:
        owned = set(df.loc[df["interviewer_id"] == iid, "interview_id"])
        assert set(interviews_to_revisit(analysis4, iid)) <= owned


def test_speeder_revisits_are_short_interviews(dataset4, analysis4):
    df, truth = dataset4
    speeder = next(i for i, s in truth.fabricators.items() if s == "speeder")
    ids = interviews_to_revisit(analysis4, speeder)
    mine = df[df["interviewer_id"] == speeder]
    minutes = (
        mine["end"].astype("datetime64[s]") - mine["start"].astype("datetime64[s]")
    ).dt.total_seconds() / 60
    chosen = minutes[mine["interview_id"].isin(ids).to_numpy()]
    assert (chosen < 15).all()


def test_copier_revisits_include_planted_copies(dataset4, analysis4):
    _, truth = dataset4
    copier = next(i for i, s in truth.fabricators.items() if s == "copier")
    ids = set(interviews_to_revisit(analysis4, copier))
    members = {x for pair in truth.copy_pairs for x in pair}
    assert ids <= members


def test_evidence_is_bounded_and_complete(analysis4):
    kernel = analysis4.kernels[0]
    evidence = interview_evidence(kernel, kernel.interviewers[0])
    assert list(evidence.columns) == INDICATORS
    assert evidence.to_numpy().min() >= 0.0
    assert evidence.to_numpy().max() <= 1.0


def test_recall_property():
    assert Quality(12, 7, 8, 2).recall == pytest.approx(0.875)


def test_rank_order_matches_ranking_table(analysis4):
    assert list(rank_order(analysis4.scores.distance)) == list(analysis4.ranking["interviewer_id"])
