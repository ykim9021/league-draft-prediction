"""
Load the trained model bundle and score a new (hypothetical) draft.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import joblib
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
    from lol_draft_predictor.model.features import compute_draft_features, FEATURE_COLUMNS
    from lol_draft_predictor.model.train import train_and_save, BUNDLE_PATH
else:
    from .features import compute_draft_features, FEATURE_COLUMNS
    from .train import train_and_save, BUNDLE_PATH

_bundle_cache = None


def _load_bundle(force_retrain: bool = False):
    global _bundle_cache
    if force_retrain or not BUNDLE_PATH.exists():
        train_and_save()
        _bundle_cache = None
    if _bundle_cache is None:
        _bundle_cache = joblib.load(BUNDLE_PATH)
    return _bundle_cache


def predict_win_probability(
    team1_picks: list[str],
    team2_picks: list[str],
    team1_bans: list[str],
    team2_bans: list[str],
    force_retrain: bool = False,
) -> tuple[float, dict]:
    """Returns (team1_win_probability, full_feature_dict)."""
    bundle = _load_bundle(force_retrain=force_retrain)
    tables = bundle["tables"]
    feats = compute_draft_features(team1_picks, team2_picks, team1_bans, team2_bans, tables)
    X = pd.DataFrame([[feats[c] for c in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*matmul.*", category=RuntimeWarning)
        prob_team1 = bundle["model"].predict_proba(X)[0][1]
    return float(prob_team1), feats


def known_champions() -> set[str]:
    """Champion names the trained model actually has stats for -- useful for
    validating/typo-correcting user-entered champion names before scoring."""
    bundle = _load_bundle()
    return {champ for (champ, _role) in bundle["tables"].champion_stats.keys()}


def get_tables():
    """The full-corpus LookupTables used for real predictions -- exposed so
    the scorer can check role legitimacy (games played in a given role) on
    top of the plain ML probability."""
    return _load_bundle()["tables"]


def bundle_report() -> dict:
    bundle = _load_bundle()
    return {
        "n_games": bundle["n_games"],
        "n_logged_games": bundle.get("n_logged_games", 0),
        "since_date": bundle["since_date"],
        "train_acc": bundle["train_acc"],
        "test_acc": bundle["test_acc"],
        "test_auc": bundle["test_auc"],
    }
