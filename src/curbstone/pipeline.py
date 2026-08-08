"""End to end: interviews -> indicators -> standardisation -> MCD distance -> ranking."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .indicators import RegionKernel, build_kernels, interviewer_indicators
from .schema import INDICATORS, SUSPICIOUS_DIRECTION
from .score import Scores, mcd_scores, rank_order
from .standardize import standardize

NO_INDICATOR = "-"


@dataclass
class Analysis:
    kernels: list[RegionKernel]
    indicators: pd.DataFrame  # raw indicators, index interviewer_id, `region` column
    z: pd.DataFrame  # standardised indicators
    scores: Scores
    flagged: pd.DataFrame  # contributions on the suspicious side of each indicator, else 0
    ranking: pd.DataFrame  # rank (1-based), interviewer_id, region, distance, top1, top2
    region_standardized: bool

    def kernel(self, region: str) -> RegionKernel:
        return next(k for k in self.kernels if k.region == region)


def suspicious_side(z: pd.DataFrame) -> pd.DataFrame:
    """Boolean frame: True where the standardised value lies on the fabrication side."""
    side = {
        name: (z[name] < 0 if SUSPICIOUS_DIRECTION[name] == "low" else z[name] > 0)
        for name in INDICATORS
    }
    return pd.DataFrame(side, index=z.index)[INDICATORS]


def flagged_contributions(contributions: pd.DataFrame, z: pd.DataFrame) -> pd.DataFrame:
    """Contributions kept only for indicators on the suspicious side; benign side becomes 0.

    The squared contribution has no sign, so an indicator far on the honest side (a straightlining
    share of 0 when most interviewers straightline a little) would otherwise be named as evidence.
    """
    return contributions[INDICATORS].where(suspicious_side(z), 0.0)


def top_indicators(contributions: pd.Series, n: int = 3) -> list[str]:
    """Indicator names with a positive contribution, descending; ties broken by indicator order.

    Pass flagged contributions: indicators on the benign side have contribution 0 and are never
    named. Fewer than n names come back when fewer indicators are on the suspicious side.
    """
    order = sorted(range(len(INDICATORS)), key=lambda i: (-contributions.iloc[i], i))
    return [INDICATORS[i] for i in order[:n] if contributions.iloc[i] > 0]


def analyse(df: pd.DataFrame, region_standardize: bool = True) -> Analysis:
    kernels = build_kernels(df)
    return analyse_kernels(kernels, region_standardize)


def analyse_kernels(kernels: list[RegionKernel], region_standardize: bool = True) -> Analysis:
    indicators = interviewer_indicators(kernels)
    z = standardize(indicators, by_region=region_standardize)
    scores = mcd_scores(z)
    flagged = flagged_contributions(scores.contributions, z)
    order = rank_order(scores.distance)
    rows = []
    for rank, iid in enumerate(order, start=1):
        top = top_indicators(flagged.loc[iid], 2)
        rows.append(
            {
                "rank": rank,
                "interviewer_id": iid,
                "region": indicators.loc[iid, "region"],
                "distance": float(scores.distance.loc[iid]),
                "top1": top[0] if top else NO_INDICATOR,
                "top2": top[1] if len(top) > 1 else NO_INDICATOR,
            }
        )
    return Analysis(
        kernels=kernels,
        indicators=indicators,
        z=z,
        scores=scores,
        flagged=flagged,
        ranking=pd.DataFrame(rows),
        region_standardized=region_standardize,
    )
