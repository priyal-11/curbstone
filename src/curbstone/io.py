"""Reading and writing the interview table and its ground-truth sidecar."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .generator import GroundTruth
from .schema import COLUMNS

INTERVIEWS_FILE = "interviews.csv"
TRUTH_FILE = "ground_truth.json"


def write_dataset(directory: Path, df: pd.DataFrame, truth: GroundTruth) -> tuple[Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    interviews = directory / INTERVIEWS_FILE
    sidecar = directory / TRUTH_FILE
    df.to_csv(interviews, index=False, lineterminator="\n")
    sidecar.write_text(json.dumps(truth.to_dict(), indent=2, sort_keys=True) + "\n")
    return interviews, sidecar


def load_interviews(directory: Path) -> pd.DataFrame:
    path = directory / INTERVIEWS_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `curbstone generate` first")
    df = pd.read_csv(path, dtype={"interview_id": str, "interviewer_id": str, "region": str})
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing columns: {', '.join(missing)}")
    return df


def load_truth(directory: Path) -> GroundTruth | None:
    path = directory / TRUTH_FILE
    if not path.exists():
        return None
    return GroundTruth.from_dict(json.loads(path.read_text()))
