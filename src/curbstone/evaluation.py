"""Ranking quality against planted ground truth."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .generator import GroundTruth


@dataclass(frozen=True)
class Quality:
    budget: int
    found: int  # planted fabricators in the back-check list
    planted: int
    honest_rural: int  # honest interviewers from rural regions in the list

    @property
    def recall(self) -> float:
        return self.found / self.planted


def evaluate(ranking: pd.DataFrame, truth: GroundTruth, budget: int) -> Quality:
    chosen = ranking.head(budget)["interviewer_id"].tolist()
    found = sum(1 for i in chosen if i in truth.fabricators)
    rural = sum(1 for i in chosen if i in truth.honest_rural)
    return Quality(budget, found, len(truth.fabricators), rural)
