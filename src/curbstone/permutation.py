"""Per-indicator permutation p-values from shuffling interviews among interviewers of a region."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .indicators import RegionKernel
from .schema import INDICATORS, SUSPICIOUS_DIRECTION

N_PERMUTATIONS = 500


def _region_pvalues(kernel: RegionKernel, seed: int, n_perm: int, region_index: int) -> np.ndarray:
    """(interviewers x indicators) one-sided p-values in the suspicious direction.

    Interviews of the region are shuffled and dealt back to interviewers with their real group
    sizes. The null values of all interviewers are pooled per indicator (they are exchangeable
    under the null), and p = (1 + #null at least as extreme) / (1 + #null).
    """
    rng = np.random.default_rng([seed, region_index])
    observed = kernel.indicator_matrix()
    null = np.empty((n_perm, len(kernel.sizes), len(INDICATORS)))
    for b in range(n_perm):
        null[b] = kernel.indicator_matrix(rng.permutation(kernel.n_interviews))
    pooled = null.reshape(-1, len(INDICATORS))
    out = np.empty_like(observed)
    total = pooled.shape[0]
    for j, name in enumerate(INDICATORS):
        sorted_null = np.sort(pooled[:, j])
        if SUSPICIOUS_DIRECTION[name] == "high":
            extreme = total - np.searchsorted(sorted_null, observed[:, j], side="left")
        else:
            extreme = np.searchsorted(sorted_null, observed[:, j], side="right")
        out[:, j] = (1 + extreme) / (1 + total)
    return out


def permutation_pvalues(
    kernels: list[RegionKernel],
    seed: int = 0,
    n_perm: int = N_PERMUTATIONS,
    regions: list[str] | None = None,
) -> pd.DataFrame:
    """p-values per interviewer (index interviewer_id) and indicator; identical for a given seed."""
    frames = []
    for region_index, kernel in enumerate(kernels):
        if regions is not None and kernel.region not in regions:
            continue
        values = _region_pvalues(kernel, seed, n_perm, region_index)
        frames.append(pd.DataFrame(values, index=kernel.interviewers, columns=INDICATORS))
    out = pd.concat(frames)
    out.index.name = "interviewer_id"
    return out.sort_index()
