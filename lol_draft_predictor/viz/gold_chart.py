"""
Renders an illustrative gold-gap-over-time chart from a DraftScore.

This is a *simulated* curve, not a reconstruction of real game telemetry
(no such telemetry exists before the game is played). It's built from the
same signals as the text narrative -- early/late lane edges, ban
pressure, pace lean, overall win probability -- shaped into a plausible
trajectory. Treat it as a visual summary of the draft read, not a
minute-by-minute forecast.

The random jitter is seeded from the team names + picks, so re-running
the same matchup produces the same chart instead of a new random one
each time.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
    from lol_draft_predictor.draft_engine.scorer import DraftScore
else:
    from ..draft_engine.scorer import DraftScore

EARLY_ROLES = ("Top", "Jungle", "Mid")
LATE_ROLES = ("Bot", "Support")


def _seed_from(*parts: str) -> int:
    digest = hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def _smoothstep(x: np.ndarray) -> np.ndarray:
    return x * x * (3 - 2 * x)


def build_gold_curve(
    score: DraftScore,
    team1_picks: list[str],
    team2_picks: list[str],
    total_minutes: int = 32,
    step: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    t = np.arange(0, total_minutes + step, step)
    progress = t / total_minutes

    lane_by_role = {e.role: (e.team1_score - e.team2_score) for e in score.lane_edges}
    early_edge = np.mean([lane_by_role.get(r, 0.0) for r in EARLY_ROLES])
    late_edge = np.mean([lane_by_role.get(r, 0.0) for r in LATE_ROLES])
    pace_norm = np.clip(score.pace_diff / 10.0, -1.0, 1.0)  # minutes -> roughly [-1, 1]

    final_amplitude = np.clip((score.team1_win_prob - 0.5) * 2, -1, 1) * 7000  # gold at game end

    # baseline smoothstep drift toward the final amplitude
    baseline = final_amplitude * _smoothstep(np.clip(progress, 0, 1))

    # early skirmish bump (peaks ~10 min), sized by early-lane edge + ban pressure
    early_center, early_width = 10.0, 6.0
    early_weight = np.exp(-((t - early_center) ** 2) / (2 * early_width ** 2))
    early_bump = (early_edge * 4000 + score.ban_pressure_diff * 1500) * early_weight

    # mid rotation/objective swing (peaks ~20 min), sized by overall lane average + synergy
    overall_lane_edge = np.mean([lane_by_role.get(r, 0.0) for r in lane_by_role])
    mid_center, mid_width = 20.0, 6.0
    mid_weight = np.exp(-((t - mid_center) ** 2) / (2 * mid_width ** 2))
    mid_bump = (overall_lane_edge * 2500 + score.synergy_diff * 2000) * mid_weight

    # late scaling swing (peaks near the end), sized by pace lean + synergy
    late_center, late_width = total_minutes - 4, 6.0
    late_weight = np.exp(-((t - late_center) ** 2) / (2 * late_width ** 2))
    late_bump = (late_edge * 2500 - pace_norm * 2000) * late_weight

    curve = baseline + early_bump + mid_bump + late_bump

    # small deterministic jitter for visual realism -- real gold graphs aren't smooth
    seed = _seed_from(str(team1_picks), str(team2_picks))
    rng = np.random.default_rng(seed)
    jitter = rng.normal(0, 150, size=t.shape)
    jitter = np.cumsum(jitter - jitter.mean())  # random-walk-ish, mean-zero
    jitter *= 0.6  # keep it a texture, not a driver

    curve = curve + jitter
    return t, curve


def render_gold_chart(
    team1_name: str,
    team2_name: str,
    score: DraftScore,
    team1_picks: list[str],
    team2_picks: list[str],
    save_path: str | Path | None = None,
    show: bool = True,
) -> Path | None:
    t, gold_diff = build_gold_curve(score, team1_picks, team2_picks)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.axhline(0, color="#888888", linewidth=1, linestyle="-")
    ax.plot(t, gold_diff, color="#2b6cb0", linewidth=2.2)
    ax.fill_between(t, gold_diff, 0, where=(gold_diff >= 0), color="#2b6cb0", alpha=0.15)
    ax.fill_between(t, gold_diff, 0, where=(gold_diff < 0), color="#c53030", alpha=0.15)

    for x, label in [(10, "typical early-skirmish window"), (20, "typical objective window")]:
        ax.axvline(x, color="#bbbbbb", linewidth=0.8, linestyle="--")
        ax.text(x, ax.get_ylim()[1] * 0.92, label, rotation=90, fontsize=7,
                color="#888888", ha="right", va="top")

    ax.set_xlabel("Game time (minutes)")
    ax.set_ylabel(f"Gold diff  ({team1_name} − {team2_name})")
    ax.set_title(
        f"Simulated draft-based gold-gap trajectory: {team1_name} vs {team2_name}\n"
        f"(illustrative -- not literal in-game telemetry)",
        fontsize=11,
    )
    ax.grid(True, alpha=0.2)

    end_val = gold_diff[-1]
    leader = team1_name if end_val >= 0 else team2_name
    ax.annotate(
        f"{leader} {'+' if end_val >= 0 else ''}{end_val:.0f}g (simulated)",
        xy=(t[-1], end_val),
        xytext=(-10, 15 if end_val >= 0 else -25),
        textcoords="offset points",
        fontsize=9,
        ha="right",
        color="#2b6cb0" if end_val >= 0 else "#c53030",
        fontweight="bold",
    )

    fig.tight_layout()

    out_path = None
    if save_path:
        out_path = Path(save_path)
        fig.savefig(out_path, dpi=150)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return out_path
