"""
Turns a DraftScore into readable text: role-legality/reliability flags,
win lean, draft composition (including AD/AP balance), player-specific
comfort reads, a lane-by-lane breakdown, and a phase-structured game-flow
summary.

This is template-driven, not a language model -- it's translating numbers
into sentences via thresholds. Treat the output as a structured,
data-informed opinion, not a guaranteed forecast.
"""

from __future__ import annotations

from .scorer import DraftScore


def _pct(x: float) -> str:
    return f"{x * 100:.0f}%"


def _describe_margin(diff: float, label_pos: str, label_neg: str, small_threshold: float = 0.02) -> str:
    if abs(diff) < small_threshold:
        return "roughly even"
    leader = label_pos if diff > 0 else label_neg
    magnitude = "slightly" if abs(diff) < 0.05 else ("clearly" if abs(diff) < 0.10 else "heavily")
    return f"{magnitude} favors {leader}"


def _role_flag_lines(team_name: str, flags) -> list[str]:
    lines = []
    for f in flags:
        if f.severity == "off-role":
            lines.append(
                f"  [!!] {team_name}: {f.champion} in {f.role} has NO recorded games in this role in "
                f"the training window -- treated as a major reliability red flag (essentially unheard "
                f"of in current pro play), not a neutral unknown."
            )
        else:
            lines.append(
                f"  [!] {team_name}: {f.champion} in {f.role} has only {f.games} recorded game(s) in "
                f"this role -- unusual/situational, scored with real but limited uncertainty."
            )
    return lines


def _comfort_lines(team_name: str, notes) -> list[str]:
    lines = []
    for n in notes:
        if n.status == "never-played-by-player":
            lines.append(
                f"  {team_name}: {n.player} has no recorded games on {n.champion} ({n.role}) -- "
                f"unproven pick for this specific player, mild risk beyond the champion's own stats."
            )
        elif abs(n.logit_delta) >= 0.15:
            direction = "well above" if n.logit_delta > 0 else "below"
            lines.append(
                f"  {team_name}: {n.player} on {n.champion} ({n.role}) -- {n.games}g at "
                f"{_pct(n.personal_win_rate)} personal win rate, {direction} the {_pct(n.meta_win_rate)} "
                f"generic meta rate for this pick -- {'plus' if n.logit_delta > 0 else 'minus'} for {team_name}."
            )
    return lines


def _damage_line(team_name: str, profile: dict[str, int]) -> str:
    total = sum(profile.values())
    unknown = profile.get("Unknown", 0)
    parts = [f"{k} {v}" for k, v in profile.items() if k != "Unknown" and v]
    summary = ", ".join(parts) if parts else "no data"
    note = ""
    if profile.get("AD", 0) >= 4:
        note = " -- heavily AD-weighted; vulnerable to armor stacking (Randuin's/Thornmail/Frozen Heart-style itemization)."
    elif profile.get("AP", 0) >= 4:
        note = " -- heavily AP-weighted; vulnerable to magic resist stacking (Spirit Visage/Force of Nature-style itemization)."
    elif profile.get("AD", 0) and profile.get("AP", 0):
        note = " -- mixed damage profile, harder for the opponent to itemize defensively against."
    unknown_note = f" ({unknown} pick(s) not in the damage-type table)" if unknown else ""
    return f"  {team_name}: {summary}{unknown_note}{note}"


def generate_narrative(team1_name: str, team2_name: str, score: DraftScore) -> str:
    lines: list[str] = []

    prob1 = score.team1_win_prob
    prob2 = 1 - prob1
    favored_name = team1_name if prob1 >= 0.5 else team2_name
    favored_prob = max(prob1, prob2)

    lines.append(f"=== Draft read: {team1_name} vs {team2_name} ===")
    lines.append("")

    # --- role-legality flags, front and center: this is the most decisive
    # signal when present, and the whole reason this project stopped
    # trusting the raw ML output blindly ---
    flag_lines = _role_flag_lines(team1_name, score.role_flags_1) + _role_flag_lines(team2_name, score.role_flags_2)
    if flag_lines:
        lines.append("DRAFT RELIABILITY FLAGS:")
        lines.extend(flag_lines)
        lines.append("")

    lines.append(
        f"Model win lean: {team1_name} {_pct(prob1)} — {team2_name} {_pct(prob2)} "
        f"({favored_name} favored)."
    )
    if abs(score.team1_win_prob - score.base_ml_prob) > 0.03:
        lines.append(
            f"  (pure historical-stats model said {_pct(score.base_ml_prob)} for {team1_name}; "
            f"adjusted for the reliability flags above and player-specific comfort below.)"
        )
    if favored_prob < 0.56 and not flag_lines:
        lines.append("This is a close draft on paper — a small edge, not a lopsided one.")
    lines.append("")

    # --- meta / synergy / bans ---
    lines.append("Draft composition:")
    lines.append(
        f"  Champion strength (recent pro win rates): "
        f"{_describe_margin(score.meta_diff, team1_name, team2_name)} "
        f"(diff {score.meta_diff:+.3f})."
    )
    lines.append(
        f"  Team synergy (historical co-pick win rate): "
        f"{_describe_margin(score.synergy_diff, team1_name, team2_name)} "
        f"(diff {score.synergy_diff:+.3f})."
    )
    lines.append(
        f"  Ban value denied: "
        f"{_describe_margin(score.ban_pressure_diff, team1_name, team2_name)} "
        f"(diff {score.ban_pressure_diff:+.3f})."
    )
    lines.append("")

    # --- damage composition ---
    lines.append("Damage composition (AD/AP balance):")
    lines.append(_damage_line(team1_name, score.damage_profile_1))
    lines.append(_damage_line(team2_name, score.damage_profile_2))
    lines.append("")

    # --- player comfort ---
    comfort_lines = _comfort_lines(team1_name, score.player_comfort_1) + _comfort_lines(team2_name, score.player_comfort_2)
    if comfort_lines:
        lines.append("Player-specific comfort (personal champion history vs. generic meta stats):")
        lines.extend(comfort_lines)
        lines.append("")

    # --- lane by lane ---
    lines.append("Lane-by-lane read (historical win rate of this exact matchup, shrunk toward 50% when data is sparse):")
    for edge in score.lane_edges:
        if edge.favored == "even":
            verdict = "even matchup"
        else:
            winner = team1_name if edge.favored == "team1" else team2_name
            strength = "slight" if edge.margin < 0.08 else ("clear" if edge.margin < 0.15 else "heavy")
            verdict = f"{strength} edge to {winner}"
        lines.append(
            f"  {edge.role:<8} {team1_name} {_pct(edge.team1_score)} vs "
            f"{team2_name} {_pct(edge.team2_score)} -> {verdict}"
        )
    lines.append("")

    # --- pacing ---
    lines.append("Game-plan lean:")
    if abs(score.pace_diff) < 1.0:
        lines.append(
            "  Both drafts trend toward a similar game length historically — no strong "
            "signal either team's composition wants to rush or stall the game."
        )
    else:
        rushing_team = team1_name if score.pace_diff < 0 else team2_name
        scaling_team = team2_name if score.pace_diff < 0 else team1_name
        lines.append(
            f"  {rushing_team}'s picks historically trend toward shorter winning games — "
            f"expect them to look for an early/mid lead and end it before {scaling_team}'s "
            f"picks (which trend toward longer winning games) fully come online."
        )
    lines.append("")

    # --- phase-structured game flow ---
    lines.append("Game flow, by phase:")
    early_roles = {"Top", "Jungle", "Mid"}
    late_roles = {"Bot", "Support"}
    early_edges = [e for e in score.lane_edges if e.role in early_roles]
    late_edges = [e for e in score.lane_edges if e.role in late_roles]

    def _phase_lean(edges) -> str:
        t1 = sum(1 for e in edges if e.favored == "team1")
        t2 = sum(1 for e in edges if e.favored == "team2")
        if t1 == t2:
            return "no clear lean either way"
        leader = team1_name if t1 > t2 else team2_name
        return f"leans {leader} ({max(t1, t2)}/{len(edges)} contested lanes)"

    off_role_1 = [f for f in score.role_flags_1 if f.severity == "off-role"]
    off_role_2 = [f for f in score.role_flags_2 if f.severity == "off-role"]

    lines.append(f"  Early (0-15m, top/jungle/mid skirmishes): {_phase_lean(early_edges)}.")
    if off_role_1 or off_role_2:
        worse_team = team1_name if len(off_role_1) >= len(off_role_2) and off_role_1 else team2_name
        lines.append(
            f"  Expect this to compound early: {worse_team} is playing (a) pick(s) with no track "
            f"record in their assigned role, which typically shows up first as lost lane priority "
            f"and missed jungle pathing/ganks before it shows up on the scoreboard."
        )
    lines.append(f"  Mid (15-25m, objectives/rotations): {_phase_lean(score.lane_edges)}, "
                 f"ban value denied {_describe_margin(score.ban_pressure_diff, team1_name, team2_name)}.")
    lines.append(f"  Late (25m+, bot/support-led teamfighting): {_phase_lean(late_edges)}.")
    lines.append("")

    # --- likely flow / overall edge ---
    lines.append("Overall:")
    favored_lanes_1 = [e.role for e in score.lane_edges if e.favored == "team1"]
    favored_lanes_2 = [e.role for e in score.lane_edges if e.favored == "team2"]
    if favored_lanes_1:
        lines.append(f"  {team1_name} draft is set up to pressure via: {', '.join(favored_lanes_1)}.")
    if favored_lanes_2:
        lines.append(f"  {team2_name} draft is set up to pressure via: {', '.join(favored_lanes_2)}.")
    driver = "role-legality/reliability flags" if flag_lines else (
        "champion strength" if abs(score.meta_diff) >= max(abs(score.synergy_diff), 0.03) else "lane matchups/synergy"
    )
    lines.append(f"  Overall edge: {favored_name} ({_pct(favored_prob)}), driven mainly by {driver}.")
    lines.append("")
    lines.append(
        "Caveat: this is a draft-only statistical + heuristic read from real historical pro "
        "games plus explicit role-legality/comfort adjustments — it doesn't see live execution "
        "or in-game decision-making, which regularly overturns the 'better draft.'"
    )

    return "\n".join(lines)
