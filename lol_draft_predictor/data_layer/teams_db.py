"""
Team-level scouting notes.

These are *qualitative* notes about how a team tends to draft -- the kind
of thing a caster/analyst says, not something Leaguepedia's tables give
you directly. Everything quantitative (rosters, champion pools, win
rates) is pulled live from data_pipeline instead of hardcoded here,
specifically to avoid staleness: rosters change, form changes, and a
hardcoded roster would silently go wrong six months from now.

Only BLG and Hanwha Life Esports are pre-seeded, sourced from the
2025 MSI BLG vs. HLE recap transcript this project shipped with
(PS/프로관전러, blog.naver.com/thisisgame/223721100976). Treat these as a
starting point, not ground truth -- verify against recent VODs/analysis
before leaning on them heavily, and add your own entries for other teams
using the same structure.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class DraftTendencies:
    """Qualitative scouting notes, one entry per team."""

    summary: str
    pick_order_pattern: str = ""
    signature_bans: list[str] = field(default_factory=list)
    strengths: list[str] = field(default_factory=list)
    watch_outs: list[str] = field(default_factory=list)


# Keys are canonical Leaguepedia team names (data_pipeline.resolve_team(...).name).
DRAFT_NOTES: dict[str, DraftTendencies] = {
    "Bilibili Gaming": DraftTendencies(
        summary=(
            "BLG's MSI 2025 series vs. Hanwha Life showed a pattern of scouting the "
            "opponent's habitual draft order and pre-emptively cutting it off, rather than "
            "hiding tech of their own: they read HLE's fixed sequence (jungle-first, lock "
            "bot lane, defer mid/top) and shaped bans around denying the specific champions "
            "that sequence depends on."
        ),
        pick_order_pattern=(
            "Frequently gives up the top-lane 3rd pick on purpose, then uses the next ban "
            "phase to remove the counter-picks that would punish that top pick -- effectively "
            "buying top lane comfort with bans instead of pick order."
        ),
        signature_bans=["Poppy", "Jayce", "Camille"],
        strengths=[
            "Bot lane (Bin/Elk-caliber execution referenced in-transcript as 'Viper') was "
            "described as flawless across multiple different champions/roles in the series.",
            "Draft-stage scouting: consistently drafted 1-2 steps ahead of HLE's habitual pattern.",
        ],
        watch_outs=[
            "When the opponent breaks their own habitual draft pattern (as HLE did in game "
            "3-4 of that series by first-picking mid instead of jungle), BLG's opponent-modeling "
            "edge shrinks back to a even fight.",
        ],
    ),
    "Hanwha Life Esports": DraftTendencies(
        summary=(
            "Had a very consistent, almost fixed draft pattern through 2025: ban Poppy and "
            "Bard, take jungle as an early/first pick, lock in bot lane early, and leave mid/top "
            "for later picks. Effective enough to be a known, farmable pattern by the time BLG "
            "prepared for this series."
        ),
        pick_order_pattern=(
            "Ban Poppy + Bard -> jungle selected early -> bot lane locked -> mid/top decided "
            "reactively in the second ban/pick phase."
        ),
        signature_bans=["Poppy", "Bard"],
        strengths=[
            "Mid laner ('Zeka'-caliber play referenced in-transcript as 'Zeka'/'Nikto') was "
            "the single biggest game-deciding factor across the series -- described as "
            "consistently landing the decisive play (e.g. a 3-man Orianna-style ultimate to "
            "end game 4).",
            "Strong vs. tank-jungle-centered compositions when allowed to draft AD threats "
            "top+jungle (Jax/Camille-into-Nocturne/Vi style, per the transcript).",
        ],
        watch_outs=[
            "Once an opponent has scouted the fixed jungle-first/bot-lock pattern, they can "
            "pre-ban its key enablers (per the transcript: Poppy, Bard, Jayce/Camille) and "
            "force HLE into uncomfortable, non-default drafts.",
            "When forced off-pattern, adaptation was visible mid-series (by game 3 they "
            "banned their own habitual champions -- Sindra, Bard -- to signal a genuine "
            "pattern change and open with a mid-lane power pick instead of jungle).",
        ],
    ),
}


TEAM_ALIASES = {
    "BLG": "Bilibili Gaming",
    "Bilibili Gaming": "Bilibili Gaming",
    "HLE": "Hanwha Life Esports",
    "Hanwha": "Hanwha Life Esports",
    "Hanwha Life": "Hanwha Life Esports",
    "Hanwha Life Esports": "Hanwha Life Esports",
}


def get_draft_notes(canonical_team_name: str) -> DraftTendencies | None:
    return DRAFT_NOTES.get(canonical_team_name)


TEMPLATE = DraftTendencies(
    summary="<one-paragraph read on how this team approaches draft>",
    pick_order_pattern="<typical pick/ban sequencing, e.g. 'first-picks jungle, defers top'>",
    signature_bans=["<champion they ban on sight>"],
    strengths=["<lane/role/phase they win from>"],
    watch_outs=["<what breaks their game plan>"],
)
