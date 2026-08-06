"""Synthetic household survey: 6,000 interviews, 120 interviewers, 8 planted fabricators.

Everything is drawn from one seeded numpy generator, so a seed fixes the data exactly. The data is
synthetic; no real survey, person or place is represented.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .schema import ASSETS, CHILD, COLUMNS, ITEMS, LIKERT, OTHER, TRIGGER

# (name, rural, centre latitude, centre longitude)
REGIONS = [
    ("Metro", False, 12.00, 30.00),
    ("Harbor", False, 4.50, 38.00),
    ("Valley", False, -2.00, 33.00),
    ("Lakeside", False, 7.50, 41.00),
    ("Upland", True, -6.00, 36.00),
    ("Savanna", True, 1.00, 27.00),
]
INTERVIEWERS_PER_REGION = 20
INTERVIEWS_PER_REGION = 1000
FABRICATOR_STYLES = ["speeder"] * 3 + ["copier"] * 3 + ["smoother"] * 2
STYLE_INDICATORS = {
    "speeder": ["median_duration", "short_share", "skip_share"],
    "copier": ["max_similarity", "gps_concentration"],
    "smoother": ["whipple", "income_round", "asset_variance", "straightlining"],
}

_METRES_PER_DEGREE = 111_320.0
GPS_SPREAD_M = 300.0  # household scatter around an enumeration-area centre
URBAN_PARTIAL, RURAL_PARTIAL = 0.05, 0.20  # share of short partial interviews
URBAN_SATISFICE, RURAL_SATISFICE = 0.06, 0.16  # share of straightlined batteries
_ASSET_BASE = np.linspace(1.2, -1.2, 12)
_OTHER_LEVELS = [2, 3, 4, 5, 3, 2, 4, 5, 3, 4, 2, 5]
_CHILD_LEVELS = 3
_LEVELS = {name: 5 for name in LIKERT}
_LEVELS.update({name: 2 for name in ASSETS})
_LEVELS[TRIGGER] = 2
_LEVELS.update({name: _CHILD_LEVELS for name in CHILD})
_LEVELS.update({name: lv for name, lv in zip(OTHER, _OTHER_LEVELS, strict=True)})
_FIRST_DAY = np.datetime64("2026-03-02T00:00:00")


@dataclass
class GroundTruth:
    seed: int
    rural_regions: list[str]
    interviewer_region: dict[str, str]
    fabricators: dict[str, str]  # interviewer_id -> style
    copy_pairs: list[list[str]] = field(default_factory=list)  # [earlier, later] interview ids

    def to_dict(self) -> dict:
        return {
            "synthetic": True,
            "seed": self.seed,
            "rural_regions": self.rural_regions,
            "interviewer_region": self.interviewer_region,
            "fabricators": self.fabricators,
            "copy_pairs": self.copy_pairs,
        }

    @classmethod
    def from_dict(cls, raw: dict) -> GroundTruth:
        return cls(
            seed=raw["seed"],
            rural_regions=raw["rural_regions"],
            interviewer_region=raw["interviewer_region"],
            fabricators=raw["fabricators"],
            copy_pairs=raw["copy_pairs"],
        )

    @property
    def honest_rural(self) -> set[str]:
        return {
            i
            for i, r in self.interviewer_region.items()
            if r in self.rural_regions and i not in self.fabricators
        }


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _group_sizes(rng: np.random.Generator) -> np.ndarray:
    sizes = rng.integers(44, 57, INTERVIEWERS_PER_REGION)
    while sizes.sum() != INTERVIEWS_PER_REGION:
        step = 1 if sizes.sum() < INTERVIEWS_PER_REGION else -1
        i = rng.integers(INTERVIEWERS_PER_REGION)
        if 40 <= sizes[i] + step <= 60:
            sizes[i] += step
    return sizes


def _snap_ages(rng: np.random.Generator, ages: np.ndarray, p: float) -> np.ndarray:
    snap = rng.random(ages.shape) < p
    return np.where(snap, (ages + 2) // 5 * 5, ages)


def _round_income(
    rng: np.random.Generator, income: np.ndarray, style: str | None, rural: bool
) -> np.ndarray:
    n = len(income)
    if style == "smoother":
        base = np.where(rng.random(n) < 0.9, 1000, 100)
    else:
        base = rng.choice(
            [10, 100, 1000], size=n, p=[0.55, 0.25, 0.2] if rural else [0.8, 0.15, 0.05]
        )
    return (np.round(income / base) * base).astype(np.int64)


def _interviews_for(
    rng: np.random.Generator,
    n: int,
    rural: bool,
    style: str | None,
    centre: tuple[float, float],
    other_probs: list[np.ndarray],
) -> dict:
    """Arrays for one interviewer's n interviews, in chronological order."""
    speed = math.exp(rng.normal(0, 0.02))
    rate = math.exp(rng.normal(0, 0.25))
    hh = np.clip(1 + rng.poisson(2.2, n), 1, 8)
    wealth = rng.normal(0, 1, n)

    # Roster ages: head 23-62, other members adults, elders or children.
    heap_p = 0.375 if style == "smoother" else (0.05 if rural else 0.025)
    ages = []
    for size in hh:
        members = [rng.integers(23, 63)]
        for _ in range(size - 1):
            kind = rng.random()
            if kind < 0.35:
                members.append(rng.integers(23, 63))
            elif kind < 0.5:
                members.append(rng.integers(63, 86))
            else:
                members.append(rng.integers(0, 18))
        ages.append(_snap_ages(rng, np.array(members), heap_p))

    # Likert battery: a respondent attitude plus noise; some satisficers straightline.
    likert = np.clip(np.round(rng.normal(3.0, 0.8, (n, 1)) + rng.normal(0, 0.9, (n, 10))), 1, 5)
    if style == "smoother":
        bump = rng.random((n, 10)) < 0.07
        likert = np.where(bump, rng.choice([2, 4], size=(n, 10)), 3.0)
    else:
        satisficer = rng.random(n) < min(
            (RURAL_SATISFICE if rural else URBAN_SATISFICE) * rate, 0.5
        )
        likert[satisficer] = rng.integers(1, 6, satisficer.sum())[:, None]

    # Assets: ownership rises with wealth; rural households own fewer.
    shift = -1.4 if rural else 0.0
    own_p = _sigmoid(_ASSET_BASE[None, :] + 1.2 * wealth[:, None] + shift)
    assets = (rng.random((n, 12)) < own_p).astype(float)
    if style == "smoother":
        profile = (_sigmoid(_ASSET_BASE + shift) > 0.5).astype(float)
        flip = rng.random((n, 12)) < 0.05
        assets = np.where(flip, 1.0 - profile[None, :], profile[None, :])

    income = 120_000 * np.exp(0.5 * wealth) * (0.55 if rural else 1.0)
    income = _round_income(rng, income, style, rural)

    # Child module: "no children under 5" skips five follow-up items.
    p_skip = 0.8 if style == "speeder" else 0.45
    trigger = (rng.random(n) < p_skip).astype(float)
    child = rng.integers(1, _CHILD_LEVELS + 1, (n, len(CHILD))).astype(float)
    child[trigger == 1] = np.nan
    other = np.column_stack(
        [
            rng.choice(np.arange(1, lv + 1), size=n, p=p)
            for lv, p in zip(_OTHER_LEVELS, other_probs, strict=True)
        ]
    ).astype(float)
    items = np.column_stack([likert, assets, trigger, child, other])

    # Duration in minutes (rural interviews are 25% shorter); a few honest partial interviews.
    if style == "speeder":
        duration = 9.0 * np.exp(rng.normal(0, 0.2, n))
    else:
        base = 30.0 + 5.0 * hh - 4.0 * trigger
        duration = base * speed * np.exp(rng.normal(0, 0.12, n)) * (0.75 if rural else 1.0)
        partial = rng.random(n) < min((RURAL_PARTIAL if rural else URBAN_PARTIAL) * rate, 0.5)
        duration = np.where(partial, rng.uniform(8.0, 14.5, n), duration)

    day = rng.integers(0, 30, n)
    hour = np.clip(rng.normal(13.0, 4.0 * math.exp(rng.normal(0, 0.12)), n), 0.0, 23.99)
    start = _FIRST_DAY + (day * 86400 + np.round(hour * 3600)).astype("timedelta64[s]")
    end = start + np.round(duration * 60).astype("timedelta64[s]")

    # GPS: five enumeration-area centres per interviewer; copiers sit at two spots.
    sd = GPS_SPREAD_M
    if style == "copier":
        spots = rng.normal(0, 6000.0, (2, 2))
        pick = rng.integers(0, 2, n)
        offset = spots[pick] + rng.normal(0, 25.0, (n, 2))
    else:
        areas = rng.normal(0, 6000.0, (5, 2))
        pick = rng.integers(0, 5, n)
        offset = areas[pick] + rng.normal(0, sd, (n, 2))
    lat = centre[0] + offset[:, 1] / _METRES_PER_DEGREE
    lon = centre[1] + offset[:, 0] / (_METRES_PER_DEGREE * math.cos(math.radians(centre[0])))

    order = np.argsort(start, kind="stable")
    return {
        "start": start[order],
        "end": end[order],
        "ages": [ages[i] for i in order],
        "income": income[order],
        "lat": lat[order],
        "lon": lon[order],
        "items": items[order],
    }


def _plant_copies(rng: np.random.Generator, block: dict) -> list[tuple[int, int]]:
    """Overwrite 40% of the questionnaires with near-copies of earlier ones; return (src, copy)."""
    n = len(block["income"])
    n_copies = round(0.4 * n)
    first = math.ceil(0.4 * n)
    copy_pos = sorted(rng.choice(np.arange(first, n), size=n_copies, replace=False).tolist())
    is_copy = set(copy_pos)
    used: set[int] = set()
    items = block["items"]
    alterable = [j for j, name in enumerate(ITEMS) if name != TRIGGER]
    pairs = []
    for pos in copy_pos:
        candidates = [i for i in range(pos) if i not in is_copy and i not in used]
        src = int(rng.choice(candidates))
        used.add(src)
        items[pos] = items[src]
        block["ages"][pos] = block["ages"][src].copy()
        block["income"][pos] = block["income"][src]
        valid = [j for j in alterable if not np.isnan(items[pos, j])]
        for j in rng.choice(valid, size=int(rng.integers(0, 3)), replace=False):
            name = ITEMS[j]
            options = [0, 1] if name in ASSETS else list(range(1, _LEVELS[name] + 1))
            options = [v for v in options if v != items[pos, j]]
            items[pos, j] = rng.choice(options)
        pairs.append((src, pos))
    return pairs


def generate(seed: int) -> tuple[pd.DataFrame, GroundTruth]:
    """Return the interview table and its ground truth for a seed."""
    rng = np.random.default_rng(seed)
    other_probs = [rng.dirichlet(np.full(lv, 8.0)) for lv in _OTHER_LEVELS]

    interviewer_ids, interviewer_region = [], {}
    for r, (name, _rural, _lat, _lon) in enumerate(REGIONS):
        for k in range(INTERVIEWERS_PER_REGION):
            iid = f"INT-{r * INTERVIEWERS_PER_REGION + k + 1:03d}"
            interviewer_ids.append(iid)
            interviewer_region[iid] = name
    rural_regions = [name for name, rural, _, _ in REGIONS if rural]
    rural_ids = [i for i in interviewer_ids if interviewer_region[i] in rural_regions]
    urban_ids = [i for i in interviewer_ids if interviewer_region[i] not in rural_regions]
    chosen = list(rng.choice(rural_ids, 2, replace=False)) + list(
        rng.choice(urban_ids, 6, replace=False)
    )
    styles = rng.permutation(FABRICATOR_STYLES)
    fabricators = {str(i): str(s) for i, s in zip(chosen, styles, strict=True)}

    frames, copy_pairs, counter = [], [], 0
    for r, (name, rural, lat0, lon0) in enumerate(REGIONS):
        sizes = _group_sizes(rng)
        for k, n in enumerate(sizes):
            iid = interviewer_ids[r * INTERVIEWERS_PER_REGION + k]
            style = fabricators.get(iid)
            block = _interviews_for(rng, int(n), rural, style, (lat0, lon0), other_probs)
            pairs = _plant_copies(rng, block) if style == "copier" else []
            ids = [f"HH-{counter + i + 1:05d}" for i in range(n)]
            counter += int(n)
            copy_pairs += [[ids[a], ids[b]] for a, b in pairs]
            frame = pd.DataFrame(
                {
                    "interview_id": ids,
                    "interviewer_id": iid,
                    "region": name,
                    "start": pd.Series(block["start"]).dt.strftime("%Y-%m-%d %H:%M:%S"),
                    "end": pd.Series(block["end"]).dt.strftime("%Y-%m-%d %H:%M:%S"),
                    "ages": [";".join(str(int(a)) for a in ages) for ages in block["ages"]],
                    "income": block["income"],
                    "lat": np.round(block["lat"], 6),
                    "lon": np.round(block["lon"], 6),
                }
            )
            items = pd.DataFrame(block["items"], columns=ITEMS).astype("Int64")
            frames.append(pd.concat([frame, items], axis=1))
    df = pd.concat(frames, ignore_index=True)[COLUMNS]
    truth = GroundTruth(
        seed=seed,
        rural_regions=rural_regions,
        interviewer_region=interviewer_region,
        fabricators=dict(sorted(fabricators.items())),
        copy_pairs=copy_pairs,
    )
    return df, truth
