"""Back-check list: the k most suspicious interviewers and the interviews to revisit for each."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .indicators import RegionKernel
from .pipeline import Analysis, top_indicators
from .schema import INDICATORS

INTERVIEWS_PER_INTERVIEWER = 3
EVIDENCE_INDICATORS = 3


def interview_evidence(kernel: RegionKernel, interviewer: str) -> pd.DataFrame:
    """Per-interview evidence in [0, 1] for each indicator, for one interviewer's interviews.

    Each column says how much that single interview looks like the indicator's fabrication
    pattern: a shorter-than-typical duration, a straightlined battery, an age-heaped roster, a
    near-copy of a sibling questionnaire, and so on.
    """
    g = kernel.groups()[kernel.interviewers.index(interviewer)]
    typical = float(np.median(kernel.duration))
    assets = kernel.assets[g]
    modal = assets.mean(axis=0) >= 0.5
    sim_best = np.maximum(kernel.similarity[np.ix_(g, g)].max(axis=1), 0.0)
    in_range = kernel.in_range[g]
    data = {
        "median_duration": np.clip(1.0 - kernel.duration[g] / typical, 0.0, 1.0),
        "short_share": kernel.short[g].astype(float),
        "straightlining": kernel.straight[g].astype(float),
        "whipple": np.where(in_range > 0, kernel.heaped[g] / np.maximum(in_range, 1), 0.0),
        "income_round": kernel.income_round[g].astype(float),
        "skip_share": kernel.skip[g].astype(float),
        "asset_variance": np.clip(2.0 * ((assets == modal).mean(axis=1) - 0.5), 0.0, 1.0),
        "max_similarity": np.clip((sim_best - 0.5) / 0.5, 0.0, 1.0),
        "gps_concentration": kernel.near[np.ix_(g, g)].any(axis=1).astype(float),
        "off_hours": kernel.off_hours[g].astype(float),
    }
    return pd.DataFrame(data, index=kernel.interview_ids[g])[INDICATORS]


def interviews_to_revisit(analysis: Analysis, interviewer: str, n: int = 3) -> list[str]:
    """The n interviews whose evidence best matches the interviewer's top contributing indicators.

    Evidence columns are weighted by each indicator's share of the interviewer's suspicious-side
    contribution among the top three; indicators on the benign side get no weight. With no
    suspicious-side indicator the three interviews with the shortest duration evidence are used.
    Ties are broken by interview_id.
    """
    region = analysis.indicators.loc[interviewer, "region"]
    evidence = interview_evidence(analysis.kernel(region), interviewer)
    contrib = analysis.flagged.loc[interviewer]
    top = top_indicators(contrib, EVIDENCE_INDICATORS)
    if top:
        weights = contrib[top] / contrib[top].sum()
        score = (evidence[top] * weights).sum(axis=1)
    else:
        score = evidence["median_duration"]
    frame = pd.DataFrame({"score": score.to_numpy(), "id": score.index.to_numpy()})
    frame = frame.sort_values(["score", "id"], ascending=[False, True], kind="stable")
    return [str(i) for i in frame["id"].head(n)]


def backcheck_list(analysis: Analysis, budget: int) -> pd.DataFrame:
    """The top `budget` ranked interviewers with their three interviews to revisit."""
    top = analysis.ranking.head(budget).copy()
    top["revisit"] = [
        interviews_to_revisit(analysis, iid, INTERVIEWS_PER_INTERVIEWER)
        for iid in top["interviewer_id"]
    ]
    return top.reset_index(drop=True)
