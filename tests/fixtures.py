"""Hand-built interview tables for exact indicator tests."""

from __future__ import annotations

import pandas as pd

from curbstone.schema import ASSETS, CHILD, COLUMNS, ITEMS, LIKERT, OTHER, TRIGGER


def interview(
    n: int,
    interviewer: str = "INT-001",
    region: str = "North",
    start: str = "2026-03-02 10:00:00",
    minutes: float = 40.0,
    ages: str = "30;28;4",
    income: int = 123456,
    lat: float = 10.0,
    lon: float = 20.0,
    likert: list[int] | None = None,
    assets: list[int] | None = None,
    trigger: int = 0,
) -> dict:
    begin = pd.Timestamp(start)
    row = {
        "interview_id": f"HH-{n:05d}",
        "interviewer_id": interviewer,
        "region": region,
        "start": begin.strftime("%Y-%m-%d %H:%M:%S"),
        "end": (begin + pd.Timedelta(minutes=minutes)).strftime("%Y-%m-%d %H:%M:%S"),
        "ages": ages,
        "income": income,
        "lat": lat,
        "lon": lon,
    }
    likert = likert or [1 + (n + k) % 5 for k in range(10)]
    assets = assets or [(n + k) % 2 for k in range(12)]
    for name, value in zip(LIKERT, likert, strict=True):
        row[name] = value
    for name, value in zip(ASSETS, assets, strict=True):
        row[name] = value
    row[TRIGGER] = trigger
    for k, name in enumerate(CHILD):
        row[name] = None if trigger == 1 else 1 + (n + k) % 3
    for k, name in enumerate(OTHER):
        row[name] = 1 + (n * (k + 3)) % 2
    return row


def frame(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df[ITEMS] = df[ITEMS].astype(float)
    return df[COLUMNS]
