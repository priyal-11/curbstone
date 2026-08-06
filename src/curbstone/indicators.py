"""Per-interviewer fabrication indicators.

Interviews are grouped by region into `RegionKernel` objects that hold per-interview arrays and the
pairwise similarity and GPS-proximity matrices. The same kernel computes the observed indicators
and, in `permutation.py`, the indicators of shuffled interviewer assignments.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from .schema import (
    ASSETS,
    GPS_RADIUS_M,
    INCOME_ROUND_BASE,
    INDICATORS,
    LIKERT,
    OFF_HOURS_BEFORE,
    OFF_HOURS_FROM,
    SHORT_MINUTES,
    WHIPPLE_HIGH,
    WHIPPLE_LOW,
)
from .similarity import item_codes, similarity_matrix

_METRES_PER_DEGREE = 111_320.0


def whipple_index(ages) -> float:
    """Whipple index on ages 23-62: 100 x (ages ending in 0 or 5) / (one fifth of all such ages).

    100 means no preference for 0 and 5, 500 means every age is a multiple of 5. Returns nan when
    no age falls in the range. The per-interviewer `whipple` indicator in `indicator_matrix` uses
    the same formula on the ages pooled over an interviewer's interviews, but scores an interviewer
    with no age in range as the neutral 100.0 so that the indicator is always finite.
    """
    in_range = [a for a in ages if WHIPPLE_LOW <= a <= WHIPPLE_HIGH]
    if not in_range:
        return float("nan")
    heaped = sum(1 for a in in_range if a % 5 == 0)
    return 100.0 * heaped / (len(in_range) / 5.0)


def is_straightlined(row) -> bool:
    """True when every answer in the battery is present and identical."""
    values = np.asarray(row, dtype=float)
    return bool(not np.isnan(values).any() and np.all(values == values[0]))


def is_rounded_income(income) -> bool:
    """True when a positive income ends in 000."""
    return bool(income > 0 and income % INCOME_ROUND_BASE == 0)


def parse_ages(text) -> list[int]:
    if not isinstance(text, str) or not text:
        return []
    return [int(a) for a in text.split(";")]


@dataclass
class RegionKernel:
    """All interviews of one region, sorted by interviewer then interview id."""

    region: str
    interviewers: list[str]
    sizes: np.ndarray
    offsets: np.ndarray
    interview_ids: np.ndarray
    duration: np.ndarray
    short: np.ndarray
    straight: np.ndarray
    income_round: np.ndarray
    skip: np.ndarray
    off_hours: np.ndarray
    in_range: np.ndarray
    heaped: np.ndarray
    assets: np.ndarray
    # All pairs of the region, not only same-interviewer blocks: the permutation null reads the
    # blocks of shuffled interviewers. -1 on the diagonal and for pairs with too few comparable
    # items.
    similarity: np.ndarray
    near: np.ndarray  # True when two interviews are within GPS_RADIUS_M of each other

    @property
    def n_interviews(self) -> int:
        return len(self.interview_ids)

    def groups(self, order: np.ndarray | None = None) -> list[np.ndarray]:
        """Row indices per interviewer; `order` reassigns interviews to the same group sizes."""
        idx = np.arange(self.n_interviews) if order is None else order
        return [idx[o : o + s] for o, s in zip(self.offsets, self.sizes, strict=True)]

    def indicator_matrix(self, order: np.ndarray | None = None) -> np.ndarray:
        """(interviewers x INDICATORS) values for the observed or a reassigned grouping."""
        idx = np.arange(self.n_interviews) if order is None else order
        off = self.offsets
        n = self.sizes.astype(float)

        def share(values: np.ndarray) -> np.ndarray:
            return np.add.reduceat(values[idx].astype(float), off) / n

        in_range = np.add.reduceat(self.in_range[idx].astype(float), off)
        heaped = np.add.reduceat(self.heaped[idx].astype(float), off)
        whipple = np.where(in_range > 0, 100.0 * heaped / np.maximum(in_range / 5.0, 1e-9), 100.0)
        p = np.add.reduceat(self.assets[idx], off, axis=0) / n[:, None]
        asset_var = (p * (1.0 - p)).mean(axis=1)

        out = np.empty((len(self.sizes), len(INDICATORS)))
        groups = self.groups(order)
        out[:, 0] = [np.median(self.duration[g]) for g in groups]
        out[:, 1] = share(self.short)
        out[:, 2] = share(self.straight)
        out[:, 3] = whipple
        out[:, 4] = share(self.income_round)
        out[:, 5] = share(self.skip)
        out[:, 6] = asset_var
        out[:, 7] = [max(float(self.similarity[np.ix_(g, g)].max()), 0.0) for g in groups]
        out[:, 8] = [float(self.near[np.ix_(g, g)].any(axis=1).mean()) for g in groups]
        out[:, 9] = share(self.off_hours)
        return out


def build_kernels(df: pd.DataFrame) -> list[RegionKernel]:
    """One kernel per region, in region-name order."""
    kernels = []
    for region, block in df.groupby("region", sort=True):
        block = block.sort_values(["interviewer_id", "interview_id"], kind="stable")
        start = pd.to_datetime(block["start"])
        end = pd.to_datetime(block["end"])
        duration = (end - start).dt.total_seconds().to_numpy() / 60.0
        ages = [parse_ages(a) for a in block["ages"]]
        in_range = np.array([sum(WHIPPLE_LOW <= a <= WHIPPLE_HIGH for a in r) for r in ages])
        heaped = np.array(
            [sum(WHIPPLE_LOW <= a <= WHIPPLE_HIGH and a % 5 == 0 for a in r) for r in ages]
        )
        lat = block["lat"].to_numpy(dtype=float)
        lon = block["lon"].to_numpy(dtype=float)
        y = (lat - lat.mean()) * _METRES_PER_DEGREE
        x = (lon - lon.mean()) * _METRES_PER_DEGREE * np.cos(np.radians(lat.mean()))
        near = cdist(np.column_stack([x, y]), np.column_stack([x, y])) <= GPS_RADIUS_M
        np.fill_diagonal(near, False)
        likert = block[LIKERT].to_numpy(dtype=float)
        hour = start.dt.hour.to_numpy()
        sizes = block.groupby("interviewer_id", sort=True).size()
        kernels.append(
            RegionKernel(
                region=str(region),
                interviewers=[str(i) for i in sizes.index],
                sizes=sizes.to_numpy(),
                offsets=np.concatenate([[0], np.cumsum(sizes.to_numpy())[:-1]]),
                interview_ids=block["interview_id"].to_numpy(),
                duration=duration,
                short=duration < SHORT_MINUTES,
                straight=np.array([is_straightlined(r) for r in likert]),
                income_round=np.array([is_rounded_income(v) for v in block["income"]]),
                skip=block["no_child_u5"].to_numpy(dtype=float) == 1,
                off_hours=(hour < OFF_HOURS_BEFORE) | (hour >= OFF_HOURS_FROM),
                in_range=in_range,
                heaped=heaped,
                assets=block[ASSETS].to_numpy(dtype=float),
                similarity=similarity_matrix(item_codes(block)),
                near=near,
            )
        )
    return kernels


def interviewer_indicators(kernels: list[RegionKernel]) -> pd.DataFrame:
    """Raw indicators per interviewer (index interviewer_id) with a `region` column."""
    frames = []
    for k in kernels:
        frame = pd.DataFrame(k.indicator_matrix(), index=k.interviewers, columns=INDICATORS)
        frame.insert(0, "region", k.region)
        frames.append(frame)
    out = pd.concat(frames)
    out.index.name = "interviewer_id"
    return out.sort_index()
