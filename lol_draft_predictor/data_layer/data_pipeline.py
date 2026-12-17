"""
Higher-level queries built on top of leaguepedia_client.cargoquery().

Everything here reads from Leaguepedia's Cargo tables:
  - Teams            : canonical team names/regions
  - ScoreboardGames  : one row per game, with both teams' picks/bans, winner, patch
  - ScoreboardPlayers: one row per player per game, with champion/role/win

Role order in Team1Picks/Team2Picks and Team1Players/Team2Players is
consistently Top, Jungle, Mid, Bot, Support -- that's a Leaguepedia data
convention, not something we infer.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .leaguepedia_client import cargoquery

ROLE_ORDER = ["Top", "Jungle", "Mid", "Bot", "Support"]

# Only recent-patch pro games are relevant to current drafting decisions --
# older data dilutes the signal with a stale meta. Bump this forward
# yourself (e.g. to the next patch cycle's start date) as time passes;
# it's intentionally a hardcoded checkpoint, not a rolling window, so the
# training set doesn't silently drift back in time as "today" moves forward.
DEFAULT_META_SINCE = "2026-05-01"


def _split_list(value: str | None) -> list[str]:
    if not value:
        return []
    return [v.strip() for v in value.split(",") if v.strip()]


@dataclass
class TeamInfo:
    name: str
    short: str
    region: str


def resolve_team(query: str) -> TeamInfo:
    """Resolve a team name/abbreviation (e.g. 'BLG', 'Hanwha Life', 'HLE')
    to its canonical Leaguepedia team record."""
    for where in (f'Teams.Short="{query}"', f'Teams.Name="{query}"'):
        rows = cargoquery(tables="Teams", fields="Name,Short,Region", where=where, limit=1)
        if rows:
            r = rows[0]
            return TeamInfo(name=r["Name"], short=r.get("Short", ""), region=r.get("Region", ""))

    # fall back to a fuzzy LIKE match on the name
    rows = cargoquery(
        tables="Teams",
        fields="Name,Short,Region",
        where=f'Teams.Name LIKE "%{query}%"',
        limit=1,
    )
    if rows:
        r = rows[0]
        return TeamInfo(name=r["Name"], short=r.get("Short", ""), region=r.get("Region", ""))

    raise ValueError(
        f"Could not resolve team '{query}' on Leaguepedia. "
        f"Try the exact team name as it appears on lol.fandom.com."
    )


def get_recent_games(team_name: str, limit: int = 20) -> pd.DataFrame:
    """Recent games involving `team_name` (must be the canonical Leaguepedia name)."""
    fields = (
        "GameId,DateTime_UTC,Tournament,Patch,Team1,Team2,Winner,"
        "Team1Picks,Team2Picks,Team1Bans,Team2Bans,"
        "Team1Players,Team2Players,Gamelength_Number"
    )
    where = f'(ScoreboardGames.Team1="{team_name}" OR ScoreboardGames.Team2="{team_name}")'
    rows = cargoquery(
        tables="ScoreboardGames",
        fields=fields,
        where=where,
        order_by="ScoreboardGames.DateTime_UTC DESC",
        limit=limit,
    )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    for col in ("Team1Picks", "Team2Picks", "Team1Bans", "Team2Bans", "Team1Players", "Team2Players"):
        df[col] = df[col].apply(_split_list)
    df["Winner"] = pd.to_numeric(df["Winner"], errors="coerce")
    return df


def get_current_roster(team_name: str, lookback_games: int = 15) -> dict[str, str]:
    """Infer the current starting roster as the most-frequent player per
    role across the team's most recent games (majority vote, ties broken
    by recency). This sidesteps having to parse roster-change history."""
    fields = "Name,Role,DateTime_UTC,GameId"
    where = f'ScoreboardPlayers.Team="{team_name}"'
    rows = cargoquery(
        tables="ScoreboardPlayers",
        fields=fields,
        where=where,
        order_by="ScoreboardPlayers.DateTime_UTC DESC",
        limit=lookback_games * 5,
    )
    df = pd.DataFrame(rows)
    if df.empty:
        return {}

    roster: dict[str, str] = {}
    for role in ROLE_ORDER:
        role_rows = df[df["Role"] == role]
        if role_rows.empty:
            continue
        # majority vote among the most recent appearances for this role
        top_player = role_rows["Name"].value_counts().idxmax()
        roster[role] = top_player
    return roster


def get_player_champion_pool(player_name: str, role: str | None = None, limit: int = 60) -> pd.DataFrame:
    """Recent champion pool for a player: games played, win rate, most recent game."""
    fields = "Champion,Role,PlayerWin,DateTime_UTC"
    where = f'ScoreboardPlayers.Name="{player_name}"'
    if role:
        where += f' AND ScoreboardPlayers.Role="{role}"'
    rows = cargoquery(
        tables="ScoreboardPlayers",
        fields=fields,
        where=where,
        order_by="ScoreboardPlayers.DateTime_UTC DESC",
        limit=limit,
    )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["Win"] = (df["PlayerWin"] == "Yes").astype(int)
    agg = (
        df.groupby("Champion")
        .agg(games=("Win", "count"), wins=("Win", "sum"), last_played=("DateTime_UTC", "max"))
        .reset_index()
    )
    agg["win_rate"] = agg["wins"] / agg["games"]
    return agg.sort_values(["games", "win_rate"], ascending=[False, False])


def get_champion_meta_stats(since_date: str = DEFAULT_META_SINCE, limit: int = 8000) -> pd.DataFrame:
    """Pro-play pick/win rate per (Champion, Role) over a recent window.

    This is our replacement for a solo-queue tier list like OP.GG: it's
    derived straight from real pro games, which is the right population
    for predicting pro games in the first place.
    """
    since = since_date
    fields = "Champion,Role,PlayerWin,DateTime_UTC,GameId"
    where = f'ScoreboardPlayers.DateTime_UTC >= "{since}"'
    rows = cargoquery(
        tables="ScoreboardPlayers",
        fields=fields,
        where=where,
        order_by="ScoreboardPlayers.DateTime_UTC DESC",
        limit=limit,
    )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["Win"] = (df["PlayerWin"] == "Yes").astype(int)
    agg = (
        df.groupby(["Champion", "Role"])
        .agg(games=("Win", "count"), wins=("Win", "sum"))
        .reset_index()
    )
    agg["win_rate"] = agg["wins"] / agg["games"]
    total_games = df["GameId"].nunique()
    pick_rate = agg.groupby("Champion")["games"].transform("sum") / max(total_games, 1)
    agg["pick_rate"] = pick_rate
    return agg.sort_values("games", ascending=False)


def get_ban_rates(since_date: str = DEFAULT_META_SINCE, limit: int = 4000) -> pd.DataFrame:
    """Ban rate per champion over a recent window, from ScoreboardGames."""
    since = since_date
    fields = "GameId,Team1Bans,Team2Bans,DateTime_UTC"
    where = f'ScoreboardGames.DateTime_UTC >= "{since}"'
    rows = cargoquery(
        tables="ScoreboardGames",
        fields=fields,
        where=where,
        order_by="ScoreboardGames.DateTime_UTC DESC",
        limit=limit,
    )
    if not rows:
        return pd.DataFrame(columns=["Champion", "bans", "ban_rate"])
    total_games = len(rows)
    counts: dict[str, int] = {}
    for row in rows:
        for champ in _split_list(row.get("Team1Bans")) + _split_list(row.get("Team2Bans")):
            counts[champ] = counts.get(champ, 0) + 1
    out = pd.DataFrame(sorted(counts.items(), key=lambda kv: -kv[1]), columns=["Champion", "bans"])
    out["ban_rate"] = out["bans"] / total_games
    return out


def get_training_dataset(since_date: str = DEFAULT_META_SINCE, limit: int = 8000) -> pd.DataFrame:
    """Broad historical game set for model training: one row per game with
    both teams' picks/bans, side, patch, and the winning side.

    Restricted to `since_date` onward by design: older games reflect a
    different patch/meta and would dilute rather than help a "what does
    the current pro meta say" prediction. This does mean the corpus is
    smaller and lookup tables sparser (more values fall back to
    Bayesian-shrunk near-0.5 estimates) -- that's the correct tradeoff
    for relevance over sample size here, not a bug.
    """
    since = since_date
    fields = (
        "GameId,DateTime_UTC,Tournament,Patch,Team1,Team2,Winner,Gamelength_Number,"
        "Team1Picks,Team2Picks,Team1Bans,Team2Bans"
    )
    where = f'ScoreboardGames.DateTime_UTC >= "{since}" AND ScoreboardGames.Winner IS NOT NULL'
    rows = cargoquery(
        tables="ScoreboardGames",
        fields=fields,
        where=where,
        order_by="ScoreboardGames.DateTime_UTC DESC",
        limit=limit,
        cache_ttl_sec=12 * 3600,
    )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    for col in ("Team1Picks", "Team2Picks", "Team1Bans", "Team2Bans"):
        df[col] = df[col].apply(_split_list)
    df["Winner"] = pd.to_numeric(df["Winner"], errors="coerce")
    df = df.dropna(subset=["Winner"])
    # keep only well-formed 5v5 drafts -- partial/forfeited records are noise for training
    df = df[df["Team1Picks"].apply(len).eq(5) & df["Team2Picks"].apply(len).eq(5)]
    return df.reset_index(drop=True)
