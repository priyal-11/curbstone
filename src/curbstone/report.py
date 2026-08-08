"""Plain-text tables for the CLI and the demo."""

from __future__ import annotations

import pandas as pd

from .evaluation import Quality
from .generator import GroundTruth
from .pipeline import NO_INDICATOR
from .schema import INDICATORS

_SHORT_NAMES = [
    "dur_med",
    "short",
    "straight",
    "whipple",
    "inc_round",
    "skip",
    "asset_var",
    "max_sim",
    "gps",
    "off_hrs",
]


def backcheck_table(backcheck: pd.DataFrame, truth: GroundTruth | None = None) -> str:
    header = (
        f"{'rank':>4}  {'interviewer':<11} {'region':<9} {'distance':>9}  {'top indicators':<34}"
    )
    header += "  interviews to revisit"
    if truth is not None:
        header += "  planted"
    lines = [header]
    for row in backcheck.itertuples():
        named = [n for n in (row.top1, row.top2) if n != NO_INDICATOR]
        line = (
            f"{row.rank:>4}  {row.interviewer_id:<11} {row.region:<9} {row.distance:>9.2f}  "
            f"{', '.join(named) or '-':<34}  {' '.join(row.revisit)}"
        )
        if truth is not None:
            line += f"  {truth.fabricators.get(row.interviewer_id, '-')}"
        lines.append(line)
    return "\n".join(lines)


def quality_line(label: str, quality: Quality) -> str:
    return (
        f"{label}: {quality.found}/{quality.planted} planted fabricators in the top "
        f"{quality.budget} (recall {quality.recall:.3f}), "
        f"honest rural interviewers in the list: {quality.honest_rural}"
    )


def indicator_table(indicators: pd.DataFrame) -> str:
    short = dict(zip(INDICATORS, _SHORT_NAMES, strict=True))
    header = f"{'interviewer':<11} {'region':<9} " + " ".join(f"{short[n]:>9}" for n in INDICATORS)
    lines = [header]
    for iid, row in indicators.iterrows():
        values = " ".join(f"{row[n]:>9.3f}" for n in INDICATORS)
        lines.append(f"{iid:<11} {row['region']:<9} {values}")
    return "\n".join(lines)


def explain_table(raw: pd.Series, z: pd.Series, contribution: pd.Series, pvalue: pd.Series) -> str:
    """One row per indicator, suspicious-side rows first by contribution.

    `contribution` is the flagged contribution: 0 for an indicator on the benign side, which is
    listed after the others with side "benign" and never counts as evidence.
    """
    lines = [
        f"{'indicator':<18} {'value':>10} {'robust z':>9} {'side':>10} {'contribution':>13} "
        f"{'p-value':>8}"
    ]
    order = sorted(range(len(INDICATORS)), key=lambda i: (-contribution.iloc[i], i))
    for i in order:
        name = INDICATORS[i]
        side = "suspicious" if contribution[name] > 0 else "benign"
        lines.append(
            f"{name:<18} {raw[name]:>10.3f} {z[name]:>9.2f} {side:>10} {contribution[name]:>13.2f} "
            f"{pvalue[name]:>8.4f}"
        )
    return "\n".join(lines)


def pairs_table(pairs: pd.DataFrame) -> str:
    if pairs.empty:
        return "no near-duplicate pairs"
    lines = [
        f"{'interviewer':<11} {'interview A':<11} {'interview B':<11} "
        f"{'similarity':>10} {'items':>5}"
    ]
    for row in pairs.itertuples():
        lines.append(
            f"{row.interviewer_id:<11} {row.interview_a:<11} {row.interview_b:<11} "
            f"{row.similarity:>10.3f} {row.compared_items:>5}"
        )
    return "\n".join(lines)
