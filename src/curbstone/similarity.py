"""Near-duplicate questionnaires: share of identical answers across the 40 items."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .schema import (
    ITEMS,
    MIN_COMPARED_ITEMS,
    SIMILARITY_THRESHOLD_DEN,
    SIMILARITY_THRESHOLD_NUM,
)


def item_codes(df: pd.DataFrame) -> np.ndarray:
    """Questionnaire answers as int16 codes, -1 where the item was skipped."""
    values = df[ITEMS].to_numpy(dtype=float)
    return np.where(np.isnan(values), -1, values).astype(np.int16)


def match_counts(codes: np.ndarray, block: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """Pairwise (matching items, comparable items); skipped items are excluded from both."""
    n = codes.shape[0]
    valid = codes >= 0
    matches = np.zeros((n, n), dtype=np.int16)
    compared = np.zeros((n, n), dtype=np.int16)
    for lo in range(0, n, block):
        hi = min(lo + block, n)
        both = valid[lo:hi, None, :] & valid[None, :, :]
        same = (codes[lo:hi, None, :] == codes[None, :, :]) & both
        matches[lo:hi] = same.sum(axis=2)
        compared[lo:hi] = both.sum(axis=2)
    return matches, compared


def similarity_matrix(codes: np.ndarray) -> np.ndarray:
    """Share of identical answers per pair; -1 on the diagonal or with too few comparable items."""
    matches, compared = match_counts(codes)
    sim = np.full(matches.shape, -1.0, dtype=np.float32)
    ok = compared >= MIN_COMPARED_ITEMS
    sim[ok] = matches[ok] / compared[ok]
    np.fill_diagonal(sim, -1.0)
    return sim


def near_duplicate_pairs(df: pd.DataFrame) -> pd.DataFrame:
    """Pairs with >= 90% identical answers, compared only within one interviewer (blocking)."""
    rows = []
    for interviewer, block in df.groupby("interviewer_id", sort=True):
        block = block.sort_values("interview_id", kind="stable")
        ids = block["interview_id"].to_numpy()
        matches, compared = match_counts(item_codes(block))
        hit = (compared >= MIN_COMPARED_ITEMS) & (
            matches * SIMILARITY_THRESHOLD_DEN >= SIMILARITY_THRESHOLD_NUM * compared
        )
        for i, j in zip(*np.nonzero(np.triu(hit, k=1)), strict=True):
            rows.append(
                (
                    interviewer,
                    ids[i],
                    ids[j],
                    float(matches[i, j]) / float(compared[i, j]),
                    int(compared[i, j]),
                )
            )
    cols = ["interviewer_id", "interview_a", "interview_b", "similarity", "compared_items"]
    out = pd.DataFrame(rows, columns=cols)
    return out.sort_values(
        ["interviewer_id", "interview_a", "interview_b"], kind="stable"
    ).reset_index(drop=True)
