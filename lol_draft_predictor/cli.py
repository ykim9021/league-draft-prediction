"""
Interactive entry point.

Run with:
    python -m lol_draft_predictor.cli

Flow:
  1. Pick a series type (BO1/BO3/BO5) and the two teams.
  2. See each team's scouting report: qualitative draft notes (if seeded --
     see data_layer/teams_db.py), live current roster, and each starter's
     recent champion pool, all pulled fresh from Leaguepedia.
  3. For each game, type in the two teams' bans and picks (picks must be
     entered in Top, Jungle, Mid, Bot, Support order per team) and get a
     draft-based prediction: win-probability lean, lane-by-lane read,
     pacing read, and a simulated gold-gap chart.

The first run will be slow (a minute or more) because it has to pull a
historical dataset from Leaguepedia's public API and train the model;
after that, results are disk-cached under lol_draft_predictor/cache/.
"""

from __future__ import annotations

import datetime as dt
import difflib
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from lol_draft_predictor.data_layer import data_pipeline, teams_db, game_log
    from lol_draft_predictor.draft_engine.scorer import score_draft
    from lol_draft_predictor.draft_engine.narrative import generate_narrative
    from lol_draft_predictor.viz.gold_chart import render_gold_chart
    from lol_draft_predictor.model.predict import known_champions
else:
    from .data_layer import data_pipeline, teams_db, game_log
    from .draft_engine.scorer import score_draft
    from .draft_engine.narrative import generate_narrative
    from .viz.gold_chart import render_gold_chart
    from .model.predict import known_champions

ROLE_ORDER = data_pipeline.ROLE_ORDER


def _resolve(query: str) -> data_pipeline.TeamInfo:
    alias = teams_db.TEAM_ALIASES.get(query.strip())
    return data_pipeline.resolve_team(alias or query.strip())


def print_team_profile(team_query: str) -> tuple[data_pipeline.TeamInfo, dict[str, str]]:
    info = _resolve(team_query)
    print(f"\n{'=' * 60}")
    print(f"{info.name}  [{info.short}, {info.region}]")
    print("=" * 60)

    notes = teams_db.get_draft_notes(info.name)
    if notes:
        print("\nScouting notes (from seeded transcript analysis -- verify against recent form):")
        print(f"  {notes.summary}")
        if notes.pick_order_pattern:
            print(f"  Pick/ban pattern: {notes.pick_order_pattern}")
        if notes.signature_bans:
            print(f"  Signature bans: {', '.join(notes.signature_bans)}")
        for s in notes.strengths:
            print(f"  + {s}")
        for w in notes.watch_outs:
            print(f"  ! {w}")
    else:
        print("\n(No seeded scouting notes for this team -- see data_layer/teams_db.py to add your own.)")

    print("\nCurrent roster (inferred from most recent games):")
    try:
        roster = data_pipeline.get_current_roster(info.name)
    except Exception as e:
        print(f"  (couldn't fetch roster right now -- Leaguepedia lookup failed: {e})")
        roster = {}
    if not roster:
        print("  Could not infer a roster (no recent games found, or the lookup above failed).")
    for role in ROLE_ORDER:
        player = roster.get(role)
        if not player:
            continue
        try:
            pool = data_pipeline.get_player_champion_pool(player, role=role, limit=40)
        except Exception as e:
            print(f"  {role:<8} {player:<14} (couldn't fetch champion pool: {e})")
            continue
        if pool.empty:
            print(f"  {role:<8} {player}")
            continue
        top = pool.head(4)
        champs = ", ".join(f"{r.Champion} ({r.games}g, {r.win_rate * 100:.0f}%wr)" for r in top.itertuples())
        print(f"  {role:<8} {player:<14} recent pool: {champs}")

    try:
        recent = data_pipeline.get_recent_games(info.name, limit=10)
        if not recent.empty:
            wins = ((recent["Team1"] == info.name) & (recent["Winner"] == 1)).sum() + (
                (recent["Team2"] == info.name) & (recent["Winner"] == 2)
            ).sum()
            print(f"\nLast {len(recent)} games: {wins}W-{len(recent) - wins}L")
    except Exception as e:
        print(f"\n  (couldn't fetch recent form -- Leaguepedia lookup failed: {e})")
    print()
    return info, roster


def _normalize_champion(name: str, known: set[str]) -> str:
    """Fix minor typos/casing against the model's known champion names
    (e.g. 'kaisa' -> "Kai'Sa"). Falls back to the user's original spelling
    -- unmatched by name -- if no close match exists, which will just get
    treated as an unseen champion (neutral stats) downstream."""
    if name in known:
        return name
    matches = difflib.get_close_matches(name, known, n=1, cutoff=0.75)
    if matches:
        print(f"  (interpreting '{name}' as '{matches[0]}')")
        return matches[0]
    print(f"  (warning: '{name}' not found in the model's champion data -- "
          f"it'll be scored with neutral/default stats)")
    return name


def _prompt_champion_list(label: str, expected: int | None = 5, known: set[str] | None = None) -> list[str]:
    while True:
        raw = input(f"{label}: ").strip()
        champs = [c.strip() for c in raw.split(",") if c.strip()]
        if expected is not None and len(champs) != expected:
            print(f"  (expected {expected} champions, got {len(champs)} -- try again)")
            continue
        if known:
            champs = [_normalize_champion(c, known) for c in champs]
        return champs


def prompt_single_game_draft(team1_name: str, team2_name: str) -> dict:
    print(f"\nEnter draft for {team1_name} vs {team2_name}.")
    print(f"Picks must be in role order: {', '.join(ROLE_ORDER)}.\n")
    known = known_champions()
    team1_bans = _prompt_champion_list(f"{team1_name} bans (comma-separated, up to 5)", expected=None, known=known)
    team2_bans = _prompt_champion_list(f"{team2_name} bans (comma-separated, up to 5)", expected=None, known=known)
    team1_picks = _prompt_champion_list(f"{team1_name} picks ({'/'.join(ROLE_ORDER)})", expected=5, known=known)
    team2_picks = _prompt_champion_list(f"{team2_name} picks ({'/'.join(ROLE_ORDER)})", expected=5, known=known)
    return {
        "team1_picks": team1_picks,
        "team2_picks": team2_picks,
        "team1_bans": team1_bans,
        "team2_bans": team2_bans,
    }


def predict_and_report(
    team1_name: str,
    team2_name: str,
    team1_picks: list[str],
    team2_picks: list[str],
    team1_bans: list[str],
    team2_bans: list[str],
    team1_roster: dict[str, str] | None = None,
    team2_roster: dict[str, str] | None = None,
    game_label: str = "",
    save_chart_path: str | Path | None = None,
    show_chart: bool = True,
):
    score = score_draft(
        team1_picks, team2_picks, team1_bans, team2_bans,
        team1_roster=team1_roster, team2_roster=team2_roster,
    )
    print(f"\n{'#' * 60}")
    if game_label:
        print(f"# {game_label}")
        print("#" * 60)
    print(generate_narrative(team1_name, team2_name, score))
    render_gold_chart(
        team1_name, team2_name, score, team1_picks, team2_picks,
        save_path=save_chart_path, show=show_chart,
    )
    return score


def _series_target_wins(series_type: str) -> int:
    return {"BO1": 1, "BO3": 2, "BO5": 3}.get(series_type.upper(), 2)


def main() -> None:
    print("LoL pro-play draft predictor")
    print("Data source: Leaguepedia (lol.fandom.com) live queries + a model trained on real historical pro games.")
    try:
        if __package__ in (None, ""):
            from lol_draft_predictor.model.predict import bundle_report as _bundle_report
        else:
            from .model.predict import bundle_report as _bundle_report
        rep = _bundle_report()
        print(
            f"Model: trained on {rep['n_games']} games since {rep['since_date']} "
            f"({rep['n_logged_games']} from your own logged results). "
            f"Held-out accuracy: {rep['test_acc']*100:.0f}% (AUC {rep['test_auc']:.2f}) -- "
            f"draft alone is a real but modest signal, not a crystal ball.\n"
        )
    except Exception as e:
        print(f"(couldn't load model stats: {e})\n")

    series_type = input("Series type (BO1/BO3/BO5): ").strip().upper() or "BO3"
    team1_query = input("Team 1: ").strip()
    team2_query = input("Team 2: ").strip()

    try:
        info1, roster1 = print_team_profile(team1_query)
        info2, roster2 = print_team_profile(team2_query)
    except Exception as e:
        print(
            f"\nCouldn't resolve one of the teams via Leaguepedia ({e}).\n"
            f"This is usually their public API's shared rate limit -- wait a bit and re-run, "
            f"or double-check the team name matches its Leaguepedia page."
        )
        return

    target_wins = _series_target_wins(series_type)
    wins = {info1.name: 0, info2.name: 0}
    game_num = 1

    while max(wins.values()) < target_wins:
        draft = prompt_single_game_draft(info1.name, info2.name)
        predict_and_report(
            info1.name, info2.name,
            draft["team1_picks"], draft["team2_picks"],
            draft["team1_bans"], draft["team2_bans"],
            team1_roster=roster1, team2_roster=roster2,
            game_label=f"Game {game_num} ({series_type})",
            show_chart=True,
        )

        _collect_postgame_report(info1.name, info2.name, draft, wins, series_type, game_num)

        if max(wins.values()) >= target_wins:
            break
        again = input("\nPredict another game? (y/n): ").strip().lower()
        if again != "y":
            break
        game_num += 1

    print("\nDone.")


def _ask_optional(prompt: str, cast=str):
    raw = input(prompt).strip()
    if not raw:
        return None
    if cast is str:
        return raw
    try:
        return cast(raw)
    except ValueError:
        print("  (couldn't parse that, leaving it blank)")
        return None


def _collect_postgame_report(team1_name: str, team2_name: str, draft: dict, wins: dict, series_type: str, game_num: int) -> None:
    """Asks who won plus a handful of optional follow-ups, and logs the
    complete record to disk so it can be included next time the model is
    retrained (see data_layer/game_log.py). Only Winner + Gamelength_Number
    actually feed the model today -- the rest is captured for the record
    and for future feature work, which the prompts below say explicitly."""
    print(f"\n--- Actual result for game {game_num} (optional, but this is how the model improves) ---")
    result = input(f"Who actually won? [{team1_name} / {team2_name} / skip]: ").strip()
    winner = None
    if result == team1_name:
        winner = 1
        wins[team1_name] += 1
    elif result == team2_name:
        winner = 2
        wins[team2_name] += 1
    elif result:
        print("  (not recognized, not counted toward series score)")

    if winner:
        print(f"Series score: {team1_name} {wins[team1_name]} - {wins[team2_name]} {team2_name}")

    if not winner:
        return  # nothing usable to log without a winner

    print("A few more questions -- hit enter to skip any of them:")
    gamelength = _ask_optional("  Game length in minutes (e.g. 31.5): ", float)
    first_blood = _ask_optional(f"  First blood side [{team1_name}/{team2_name}]: ")
    first_dragon = _ask_optional(f"  First dragon side [{team1_name}/{team2_name}]: ")
    first_baron = _ask_optional(f"  First baron side [{team1_name}/{team2_name}]: ")
    team1_kills = _ask_optional(f"  {team1_name} kills: ", int)
    team2_kills = _ask_optional(f"  {team2_name} kills: ", int)
    gold_diff = _ask_optional(f"  Final gold diff, {team1_name} minus {team2_name} (negative if {team2_name} ahead): ", float)
    mvp = _ask_optional("  MVP / standout player: ")
    notes = _ask_optional("  Any notes on how the game actually played out: ")

    record = {
        "logged_at": dt.datetime.utcnow().isoformat(),
        "DateTime_UTC": dt.datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
        "Team1": team1_name,
        "Team2": team2_name,
        "Winner": winner,
        "Team1Picks": draft["team1_picks"],
        "Team2Picks": draft["team2_picks"],
        "Team1Bans": draft["team1_bans"],
        "Team2Bans": draft["team2_bans"],
        "Gamelength_Number": gamelength,
        "first_blood_side": first_blood,
        "first_dragon_side": first_dragon,
        "first_baron_side": first_baron,
        "team1_kills": team1_kills,
        "team2_kills": team2_kills,
        "final_gold_diff_team1_minus_team2": gold_diff,
        "mvp_player": mvp,
        "notes": notes,
        "series_type": series_type,
        "game_num": game_num,
    }
    game_log.append_game_record(record)
    print(f"  Logged to {game_log.LOG_PATH.name} -- run `python -m lol_draft_predictor.model.train` "
          f"to fold it into the next model retrain.")


if __name__ == "__main__":
    main()
