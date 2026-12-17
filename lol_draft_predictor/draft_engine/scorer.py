"""
Combines the ML win-probability model with explicit, deterministic
domain-knowledge adjustments the model structurally cannot learn on its
own, then packages everything into a DraftScore that the narrative
generator and chart both consume.

Why "explicit adjustments" on top of ML at all: pro draft data never
contains a champion played wildly off its established role (nobody drafts
Ezreal jungle in a real match), so the training corpus has zero negative
examples to teach the model that this is catastrophic -- it would just
fall back to a neutral ~50% lookup for an unseen (champion, role) pair.
Since there's no data-driven way to learn "this basically never happens
and here's why," it's handled as an explicit rule instead: a role with
zero (or very few) historical appearances is scored as a severe, not
neutral, signal. Same reasoning for a specific player having zero games
on a champion they're assigned to play.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
    from lol_draft_predictor.model.predict import predict_win_probability, get_tables
    from lol_draft_predictor.model.features import ROLE_ORDER, _shrink
    from lol_draft_predictor.data_layer import data_pipeline
    from lol_draft_predictor.data_layer import champion_kb
else:
    from ..model.predict import predict_win_probability, get_tables
    from ..model.features import ROLE_ORDER, _shrink
    from ..data_layer import data_pipeline
    from ..data_layer import champion_kb

# A champion/role pairing needs at least this many historical games in the
# lookup window to count as "established" -- below that it's flagged.
ROLE_ESTABLISHED_GAMES = 3

# Logit-space penalties (not percentage points -- see _sigmoid/_logit below).
# A single off-role pick alone (logit -3.5 from a neutral 0 baseline) drops
# a 50/50 game to roughly a 3% win chance; three of them (as in a comp with
# e.g. jungle/top/mid all off-role) compounds to effectively a lock.
OFF_ROLE_LOGIT_PENALTY = 3.5   # zero recorded games in this exact role
RARE_ROLE_LOGIT_PENALTY = 1.0  # 1-2 recorded games -- unusual, not unheard of

# Player-comfort adjustment caps (logit units) -- meaningful but deliberately
# smaller than role-legality penalties: a player being unproven or excellent
# on a specific champion is a real edge, not a guaranteed-loss red flag.
PLAYER_COMFORT_MAX_LOGIT = 0.6
PLAYER_NEVER_PLAYED_LOGIT_PENALTY = 0.4
PLAYER_SHRINKAGE_PRIOR_GAMES = 4


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def _sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


@dataclass
class LaneEdge:
    role: str
    team1_score: float
    team2_score: float
    favored: str  # "team1" | "team2" | "even"
    margin: float


@dataclass
class RoleFlag:
    role: str
    champion: str
    games: int
    severity: str  # "off-role" | "rare"


@dataclass
class PlayerComfortNote:
    role: str
    champion: str
    player: str
    games: int
    personal_win_rate: float | None
    meta_win_rate: float
    logit_delta: float
    status: str  # "established" | "limited-sample" | "never-played-by-player"


@dataclass
class DraftScore:
    team1_win_prob: float
    base_ml_prob: float  # pre-adjustment, for transparency
    lane_edges: list[LaneEdge]
    meta_diff: float
    synergy_diff: float
    ban_pressure_diff: float
    pace_diff: float
    role_flags_1: list[RoleFlag]
    role_flags_2: list[RoleFlag]
    player_comfort_1: list[PlayerComfortNote]
    player_comfort_2: list[PlayerComfortNote]
    damage_profile_1: dict[str, int]
    damage_profile_2: dict[str, int]
    raw_features: dict


def _classify_lane(t1: float, t2: float, even_threshold: float = 0.03) -> str:
    if abs(t1 - t2) < even_threshold:
        return "even"
    return "team1" if t1 > t2 else "team2"


def _role_flags(picks: list[str], tables) -> list[RoleFlag]:
    flags = []
    for role, champ in zip(ROLE_ORDER, picks):
        entry = tables.champion_stats.get((champ, role))
        games = entry["games"] if entry else 0
        if games == 0:
            flags.append(RoleFlag(role, champ, 0, "off-role"))
        elif games < ROLE_ESTABLISHED_GAMES:
            flags.append(RoleFlag(role, champ, games, "rare"))
    return flags


def _role_penalty(flags: list[RoleFlag]) -> float:
    penalty = 0.0
    for f in flags:
        penalty += OFF_ROLE_LOGIT_PENALTY if f.severity == "off-role" else RARE_ROLE_LOGIT_PENALTY
    return penalty


def _player_comfort_notes(picks: list[str], roster: dict[str, str] | None, tables) -> list[PlayerComfortNote]:
    notes: list[PlayerComfortNote] = []
    if not roster:
        return notes
    for role, champ in zip(ROLE_ORDER, picks):
        player = roster.get(role)
        if not player:
            continue
        meta_entry = tables.champion_stats.get((champ, role))
        meta_rate = meta_entry["win_rate"] if meta_entry else 0.5
        try:
            pool = data_pipeline.get_player_champion_pool(player, role=role, limit=60)
        except Exception:
            continue  # live lookup failed (e.g. rate limit) -- just skip this pick's comfort read
        row = pool[pool["Champion"] == champ] if pool is not None and not pool.empty else None
        if row is not None and not row.empty:
            g = int(row.iloc[0]["games"])
            wins = int(row.iloc[0]["wins"])
            personal_rate = float(row.iloc[0]["win_rate"])
            shrunk_personal = _shrink(wins, g, prior_games=PLAYER_SHRINKAGE_PRIOR_GAMES)
            confidence = min(1.0, g / PLAYER_SHRINKAGE_PRIOR_GAMES)
            logit_delta = max(
                -PLAYER_COMFORT_MAX_LOGIT,
                min(PLAYER_COMFORT_MAX_LOGIT, (shrunk_personal - meta_rate) * 4 * confidence),
            )
            notes.append(PlayerComfortNote(
                role, champ, player, g, personal_rate, meta_rate, logit_delta,
                status="established" if g >= ROLE_ESTABLISHED_GAMES else "limited-sample",
            ))
        else:
            notes.append(PlayerComfortNote(
                role, champ, player, 0, None, meta_rate,
                -PLAYER_NEVER_PLAYED_LOGIT_PENALTY, status="never-played-by-player",
            ))
    return notes


def _comfort_total(notes: list[PlayerComfortNote]) -> float:
    return sum(n.logit_delta for n in notes)


def score_draft(
    team1_picks: list[str],
    team2_picks: list[str],
    team1_bans: list[str],
    team2_bans: list[str],
    team1_roster: dict[str, str] | None = None,
    team2_roster: dict[str, str] | None = None,
) -> DraftScore:
    base_prob, feats = predict_win_probability(team1_picks, team2_picks, team1_bans, team2_bans)
    tables = get_tables()

    role_flags_1 = _role_flags(team1_picks, tables)
    role_flags_2 = _role_flags(team2_picks, tables)
    comfort_1 = _player_comfort_notes(team1_picks, team1_roster, tables)
    comfort_2 = _player_comfort_notes(team2_picks, team2_roster, tables)

    adjusted_logit = (
        _logit(base_prob)
        - _role_penalty(role_flags_1) + _role_penalty(role_flags_2)
        + _comfort_total(comfort_1) - _comfort_total(comfort_2)
    )
    adjusted_prob = _sigmoid(adjusted_logit)

    lane_1v2 = feats["_lane_by_role_1v2"]
    lane_2v1 = feats["_lane_by_role_2v1"]
    lane_edges = [
        LaneEdge(
            role=role,
            team1_score=lane_1v2.get(role, 0.5),
            team2_score=lane_2v1.get(role, 0.5),
            favored=_classify_lane(lane_1v2.get(role, 0.5), lane_2v1.get(role, 0.5)),
            margin=abs(lane_1v2.get(role, 0.5) - lane_2v1.get(role, 0.5)),
        )
        for role in ROLE_ORDER
    ]

    return DraftScore(
        team1_win_prob=adjusted_prob,
        base_ml_prob=base_prob,
        lane_edges=lane_edges,
        meta_diff=feats["_meta_winrate_1"] - feats["_meta_winrate_2"],
        synergy_diff=feats["_synergy_1"] - feats["_synergy_2"],
        ban_pressure_diff=feats["_ban_pressure_1"] - feats["_ban_pressure_2"],
        pace_diff=feats["_pace_1"] - feats["_pace_2"],
        role_flags_1=role_flags_1,
        role_flags_2=role_flags_2,
        player_comfort_1=comfort_1,
        player_comfort_2=comfort_2,
        damage_profile_1=champion_kb.damage_profile(team1_picks),
        damage_profile_2=champion_kb.damage_profile(team2_picks),
        raw_features=feats,
    )
