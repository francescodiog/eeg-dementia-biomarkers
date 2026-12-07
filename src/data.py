"""Paths and dataset access helpers."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ds004504"
RESULTS = ROOT / "results"
GROUPS = {"A": "AD", "F": "FTD", "C": "CN"}


def load_participants() -> pd.DataFrame:
    df = pd.read_csv(DATA / "participants.tsv", sep="\t")
    df["group"] = df["Group"].map(GROUPS)
    return df


def recording_path(participant_id: str) -> Path:
    """Path of the preprocessed recording of one participant."""
    return next((DATA / "derivatives").rglob(f"{participant_id}_*.set"))