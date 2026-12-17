"""
Local log of games the user has actually reported the outcome of (and
optional extra stats) through the CLI, e.g. real official games they
watched/played, or scrims. This is how the tool "learns" beyond
Leaguepedia's public data: every completed game you log here becomes an
extra training row the next time you retrain the model.

Stored as JSONL (one JSON object per line) at cache/user_reported_games.jsonl
so it's human-inspectable/editable and trivially appendable.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

LOG_PATH = Path(__file__).resolve().parent.parent / "cache" / "user_reported_games.jsonl"

ROLE_ORDER = ["Top", "Jungle", "Mid", "Bot", "Support"]


def append_game_record(record: dict) -> None:
    LOG_PATH.parent.mkdir(exist_ok=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def load_all_records() -> list[dict]:
    if not LOG_PATH.exists():
        return []
    records = []
    with open(LOG_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def load_logged_games_as_training_rows() -> pd.DataFrame:
    """Same column schema as data_pipeline.get_training_dataset()'s output,
    so it can be concatenated directly for model training."""
    records = load_all_records()
    rows = []
    for i, r in enumerate(records):
        picks1, picks2 = r.get("Team1Picks"), r.get("Team2Picks")
        winner = r.get("Winner")
        if not picks1 or not picks2 or len(picks1) != 5 or len(picks2) != 5 or winner not in (1, 2):
            continue  # incomplete/malformed record, e.g. user skipped picks -- can't use it for training
        rows.append({
            "GameId": f"user_log_{i}",
            "DateTime_UTC": r.get("DateTime_UTC") or r.get("logged_at"),
            "Tournament": r.get("Tournament", "User-logged"),
            "Patch": r.get("Patch", ""),
            "Team1": r.get("Team1", ""),
            "Team2": r.get("Team2", ""),
            "Winner": winner,
            "Gamelength_Number": r.get("Gamelength_Number"),
            "Team1Picks": picks1,
            "Team2Picks": picks2,
            "Team1Bans": r.get("Team1Bans") or [],
            "Team2Bans": r.get("Team2Bans") or [],
        })
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["Winner"] = pd.to_numeric(df["Winner"], errors="coerce")
    return df
