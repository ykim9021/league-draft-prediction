"""
Feature engineering for the draft win-probability model.

All lookup tables (champion win rate, lane matchups, pair synergy) are
aggregate stats over historical games. For a few thousand pro games
spread across hundreds of champions, most individual matchup/synergy
cells have very few samples -- so every rate is Bayesian-shrunk toward
0.5 by sample count instead of trusted at face value with 2 games of
evidence.

Leakage control: a naive approach that builds these tables from a corpus
and then scores that *same* corpus with them is leaky -- each game
contributes to the very aggregate it's later evaluated against, which
inflates accuracy. Two mechanisms avoid that here:
  - RawStats keeps raw (wins, games) counts rather than pre-shrunk rates,
    so training features can be computed leave-one-out: each row's own
    contribution is subtracted before computing that row's rates
    (see build_feature_matrix_loo).
  - model/train.py additionally builds RawStats from the *training*
    split only, and scores the held-out test split against those
    train-only stats -- so test games never contribute to the numbers
    used to score them, even indirectly.
For actually predicting a new, real draft (not in the historical corpus
at all), no leave-one-out is needed -- see compute_draft_features, which
uses a plain LookupTables built from the full corpus for maximum data.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

ROLE_ORDER = ["Top", "Jungle", "Mid", "Bot", "Support"]

SHRINKAGE_PRIOR_GAMES = 10  # pseudo-games of "0.5" evidence blended into every rate


def _shrink(wins: float, games: float, prior_games: int = SHRINKAGE_PRIOR_GAMES) -> float:
    games = max(games, 0)
    wins = min(max(wins, 0), games) if games else 0
    return (wins + prior_games * 0.5) / (games + prior_games)


@dataclass
class RawStats:
    champ_wins: dict[tuple[str, str], int] = field(default_factory=dict)
    champ_games: dict[tuple[str, str], int] = field(default_factory=dict)
    lane_wins: dict[tuple[str, str, str], int] = field(default_factory=dict)
    lane_games: dict[tuple[str, str, str], int] = field(default_factory=dict)
    pair_wins: dict[frozenset, int] = field(default_factory=dict)
    pair_games: dict[frozenset, int] = field(default_factory=dict)
    champ_win_gamelength_sum: dict[str, float] = field(default_factory=dict)
    champ_win_gamelength_n: dict[str, int] = field(default_factory=dict)
    global_avg_win_gamelength: float | None = None
    total_games: int = 0
    # champion -> list of (win_rate) across roles it's been banned/played in,
    # precomputed once for fast ban-pressure lookups
    champ_best_role_rate: dict[str, float] = field(default_factory=dict)


def build_raw_stats(training_df: pd.DataFrame) -> RawStats:
    if training_df.empty:
        return RawStats()

    raw = RawStats(total_games=len(training_df))
    all_win_gamelengths: list[float] = []
    has_gamelength = "Gamelength_Number" in training_df.columns

    for _, row in training_df.iterrows():
        team1_won = row["Winner"] == 1
        gamelength = None
        if has_gamelength:
            try:
                gamelength = float(row["Gamelength_Number"])
            except (TypeError, ValueError):
                gamelength = None

        for picks_col, won in [("Team1Picks", team1_won), ("Team2Picks", not team1_won)]:
            picks = row[picks_col]
            if len(picks) != 5:
                continue
            for role, champ in zip(ROLE_ORDER, picks):
                key = (champ, role)
                raw.champ_games[key] = raw.champ_games.get(key, 0) + 1
                if won:
                    raw.champ_wins[key] = raw.champ_wins.get(key, 0) + 1
                    if gamelength is not None:
                        raw.champ_win_gamelength_sum[champ] = raw.champ_win_gamelength_sum.get(champ, 0.0) + gamelength
                        raw.champ_win_gamelength_n[champ] = raw.champ_win_gamelength_n.get(champ, 0) + 1
                        all_win_gamelengths.append(gamelength)

            for i in range(5):
                for j in range(i + 1, 5):
                    pair = frozenset((picks[i], picks[j]))
                    raw.pair_games[pair] = raw.pair_games.get(pair, 0) + 1
                    if won:
                        raw.pair_wins[pair] = raw.pair_wins.get(pair, 0) + 1

        t1_picks, t2_picks = row["Team1Picks"], row["Team2Picks"]
        if len(t1_picks) == 5 and len(t2_picks) == 5:
            for role, c1, c2 in zip(ROLE_ORDER, t1_picks, t2_picks):
                k12, k21 = (role, c1, c2), (role, c2, c1)
                raw.lane_games[k12] = raw.lane_games.get(k12, 0) + 1
                raw.lane_games[k21] = raw.lane_games.get(k21, 0) + 1
                if team1_won:
                    raw.lane_wins[k12] = raw.lane_wins.get(k12, 0) + 1
                else:
                    raw.lane_wins[k21] = raw.lane_wins.get(k21, 0) + 1

    raw.global_avg_win_gamelength = (
        sum(all_win_gamelengths) / len(all_win_gamelengths) if all_win_gamelengths else None
    )

    best_rate: dict[str, float] = {}
    for (champ, _role), games in raw.champ_games.items():
        rate = _shrink(raw.champ_wins.get((champ, _role), 0), games)
        if champ not in best_rate or rate > best_rate[champ]:
            best_rate[champ] = rate
    raw.champ_best_role_rate = best_rate

    return raw


@dataclass
class LookupTables:
    champion_stats: dict[tuple[str, str], dict]  # (champion, role) -> {win_rate, pick_rate, games, pace_offset_minutes}
    lane_matchups: dict[tuple[str, str, str], dict]  # (role, champ, opp_champ) -> {win_rate, games}
    synergy: dict[frozenset, dict]  # {champA, champB} -> {win_rate, games}
    total_games: int
    champ_best_role_rate: dict[str, float] = field(default_factory=dict)


def lookup_tables_from_raw(raw: RawStats) -> LookupTables:
    if raw.total_games == 0:
        return LookupTables({}, {}, {}, 0, {})

    champion_stats = {
        key: {
            "win_rate": _shrink(raw.champ_wins.get(key, 0), games),
            "pick_rate": games / raw.total_games,
            "games": games,
            "pace_offset_minutes": (
                (raw.champ_win_gamelength_sum.get(key[0], 0.0) / raw.champ_win_gamelength_n[key[0]])
                - raw.global_avg_win_gamelength
                if key[0] in raw.champ_win_gamelength_n and raw.global_avg_win_gamelength is not None
                else 0.0
            ),
        }
        for key, games in raw.champ_games.items()
    }
    lane_matchups = {
        key: {"win_rate": _shrink(raw.lane_wins.get(key, 0), games), "games": games}
        for key, games in raw.lane_games.items()
    }
    synergy = {
        key: {"win_rate": _shrink(raw.pair_wins.get(key, 0), games), "games": games}
        for key, games in raw.pair_games.items()
    }
    return LookupTables(champion_stats, lane_matchups, synergy, raw.total_games, raw.champ_best_role_rate)


def _avg_champion_stat(picks: list[str], stat: str, tables: LookupTables) -> float:
    default = 0.5 if stat == "win_rate" else 0.0
    vals = []
    for role, champ in zip(ROLE_ORDER, picks):
        entry = tables.champion_stats.get((champ, role))
        vals.append(entry[stat] if entry else default)
    return sum(vals) / len(vals) if vals else default


def _avg_pace(picks: list[str], tables: LookupTables) -> float:
    return _avg_champion_stat(picks, "pace_offset_minutes", tables)


def _avg_synergy(picks: list[str], tables: LookupTables) -> float:
    if len(picks) < 2:
        return 0.5
    vals = []
    for i in range(len(picks)):
        for j in range(i + 1, len(picks)):
            entry = tables.synergy.get(frozenset((picks[i], picks[j])))
            vals.append(entry["win_rate"] if entry else 0.5)
    return sum(vals) / len(vals) if vals else 0.5


def _lane_scores_by_role(own_picks: list[str], opp_picks: list[str], tables: LookupTables) -> dict[str, float]:
    if len(own_picks) != 5 or len(opp_picks) != 5:
        return {role: 0.5 for role in ROLE_ORDER}
    scores = {}
    for role, own, opp in zip(ROLE_ORDER, own_picks, opp_picks):
        entry = tables.lane_matchups.get((role, own, opp))
        scores[role] = entry["win_rate"] if entry else 0.5
    return scores


def _avg_lane_score(own_picks: list[str], opp_picks: list[str], tables: LookupTables) -> float:
    scores = _lane_scores_by_role(own_picks, opp_picks, tables)
    return sum(scores.values()) / len(scores) if scores else 0.5


def _ban_pressure(bans: list[str], tables: LookupTables) -> float:
    """How much value a team denied via bans, proxied by the champion's best
    (across roles) historical win rate. Not self-referential: a champion
    banned in a game was, by definition, not picked in that same game, so
    this doesn't need leave-one-out treatment."""
    if not bans:
        return 0.0
    vals = [tables.champ_best_role_rate.get(champ, 0.5) for champ in bans]
    return sum(vals) / len(vals)


def compute_draft_features(
    team1_picks: list[str],
    team2_picks: list[str],
    team1_bans: list[str],
    team2_bans: list[str],
    tables: LookupTables,
) -> dict[str, float]:
    """Feature vector from Team1's perspective, for scoring a real/new draft
    against the full-corpus lookup tables. Positive diffs favor Team1."""
    meta_wr_1 = _avg_champion_stat(team1_picks, "win_rate", tables)
    meta_wr_2 = _avg_champion_stat(team2_picks, "win_rate", tables)
    pick_rate_1 = _avg_champion_stat(team1_picks, "pick_rate", tables)
    pick_rate_2 = _avg_champion_stat(team2_picks, "pick_rate", tables)
    synergy_1 = _avg_synergy(team1_picks, tables)
    synergy_2 = _avg_synergy(team2_picks, tables)
    lane_by_role_1v2 = _lane_scores_by_role(team1_picks, team2_picks, tables)
    lane_by_role_2v1 = _lane_scores_by_role(team2_picks, team1_picks, tables)
    lane_1v2 = sum(lane_by_role_1v2.values()) / len(lane_by_role_1v2) if lane_by_role_1v2 else 0.5
    lane_2v1 = sum(lane_by_role_2v1.values()) / len(lane_by_role_2v1) if lane_by_role_2v1 else 0.5
    ban_pressure_1 = _ban_pressure(team1_bans, tables)
    ban_pressure_2 = _ban_pressure(team2_bans, tables)
    pace_1 = _avg_pace(team1_picks, tables)
    pace_2 = _avg_pace(team2_picks, tables)

    return {
        "diff_meta_winrate": meta_wr_1 - meta_wr_2,
        "diff_pick_rate": pick_rate_1 - pick_rate_2,
        "diff_synergy": synergy_1 - synergy_2,
        "diff_lane_score": lane_1v2 - lane_2v1,
        "diff_ban_pressure": ban_pressure_1 - ban_pressure_2,
        # raw (non-diff) values kept around for narrative generation, not fed to the model
        "_meta_winrate_1": meta_wr_1, "_meta_winrate_2": meta_wr_2,
        "_synergy_1": synergy_1, "_synergy_2": synergy_2,
        "_lane_1v2": lane_1v2, "_lane_2v1": lane_2v1,
        "_lane_by_role_1v2": lane_by_role_1v2, "_lane_by_role_2v1": lane_by_role_2v1,
        "_ban_pressure_1": ban_pressure_1, "_ban_pressure_2": ban_pressure_2,
        "_pace_1": pace_1, "_pace_2": pace_2,
    }


FEATURE_COLUMNS = [
    "diff_meta_winrate",
    "diff_pick_rate",
    "diff_synergy",
    "diff_lane_score",
    "diff_ban_pressure",
]


def _loo_champ_rate(picks: list[str], won: bool, raw: RawStats) -> float:
    vals = []
    for role, champ in zip(ROLE_ORDER, picks):
        key = (champ, role)
        games = raw.champ_games.get(key, 0) - 1
        wins = raw.champ_wins.get(key, 0) - (1 if won else 0)
        vals.append(_shrink(wins, games))
    return sum(vals) / len(vals) if vals else 0.5


def _loo_pick_rate(picks: list[str], raw: RawStats) -> float:
    denom = max(raw.total_games - 1, 1)
    vals = []
    for role, champ in zip(ROLE_ORDER, picks):
        games = raw.champ_games.get((champ, role), 0) - 1
        vals.append(max(games, 0) / denom)
    return sum(vals) / len(vals) if vals else 0.0


def _loo_synergy(picks: list[str], won: bool, raw: RawStats) -> float:
    vals = []
    for i in range(5):
        for j in range(i + 1, 5):
            key = frozenset((picks[i], picks[j]))
            games = raw.pair_games.get(key, 0) - 1
            wins = raw.pair_wins.get(key, 0) - (1 if won else 0)
            vals.append(_shrink(wins, games))
    return sum(vals) / len(vals) if vals else 0.5


def _loo_lane(own_picks: list[str], opp_picks: list[str], own_won: bool, raw: RawStats) -> float:
    vals = []
    for role, own, opp in zip(ROLE_ORDER, own_picks, opp_picks):
        key = (role, own, opp)
        games = raw.lane_games.get(key, 0) - 1
        wins = raw.lane_wins.get(key, 0) - (1 if own_won else 0)
        vals.append(_shrink(wins, games))
    return sum(vals) / len(vals) if vals else 0.5


def compute_draft_features_loo(row: pd.Series, raw: RawStats) -> dict[str, float]:
    """Same feature set as compute_draft_features, but for a game that IS
    part of `raw`'s corpus: subtracts that game's own contribution from
    every aggregate before computing its rates, so the model isn't
    evaluated against numbers it partly produced itself."""
    team1_won = row["Winner"] == 1
    t1, t2 = row["Team1Picks"], row["Team2Picks"]
    t1_bans, t2_bans = row["Team1Bans"], row["Team2Bans"]

    meta1 = _loo_champ_rate(t1, team1_won, raw)
    meta2 = _loo_champ_rate(t2, not team1_won, raw)
    pr1 = _loo_pick_rate(t1, raw)
    pr2 = _loo_pick_rate(t2, raw)
    syn1 = _loo_synergy(t1, team1_won, raw)
    syn2 = _loo_synergy(t2, not team1_won, raw)
    lane12 = _loo_lane(t1, t2, team1_won, raw)
    lane21 = _loo_lane(t2, t1, not team1_won, raw)
    # ban pressure isn't self-referential (see _ban_pressure docstring) --
    # fine to use the plain (non-LOO) champ_best_role_rate table directly.
    bp1 = sum(raw.champ_best_role_rate.get(c, 0.5) for c in t1_bans) / len(t1_bans) if t1_bans else 0.0
    bp2 = sum(raw.champ_best_role_rate.get(c, 0.5) for c in t2_bans) / len(t2_bans) if t2_bans else 0.0

    return {
        "diff_meta_winrate": meta1 - meta2,
        "diff_pick_rate": pr1 - pr2,
        "diff_synergy": syn1 - syn2,
        "diff_lane_score": lane12 - lane21,
        "diff_ban_pressure": bp1 - bp2,
    }


def build_feature_matrix_loo(training_df: pd.DataFrame, raw: RawStats) -> tuple[pd.DataFrame, pd.Series]:
    """For rows that ARE part of `raw` -- computes honest leave-one-out features."""
    records, targets = [], []
    for _, row in training_df.iterrows():
        feats = compute_draft_features_loo(row, raw)
        records.append(feats)
        targets.append(1 if row["Winner"] == 1 else 0)
    X = pd.DataFrame(records, columns=FEATURE_COLUMNS)
    y = pd.Series(targets, name="team1_win")
    return X, y


def build_feature_matrix_plain(df: pd.DataFrame, tables: LookupTables) -> tuple[pd.DataFrame, pd.Series]:
    """For rows that are NOT part of the corpus `tables` was built from
    (e.g. a held-out test split scored against train-only stats) -- no
    leave-one-out needed since there's nothing to subtract."""
    records, targets = [], []
    for _, row in df.iterrows():
        feats = compute_draft_features(row["Team1Picks"], row["Team2Picks"], row["Team1Bans"], row["Team2Bans"], tables)
        records.append({k: feats[k] for k in FEATURE_COLUMNS})
        targets.append(1 if row["Winner"] == 1 else 0)
    X = pd.DataFrame(records, columns=FEATURE_COLUMNS)
    y = pd.Series(targets, name="team1_win")
    return X, y
