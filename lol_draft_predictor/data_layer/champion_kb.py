"""
Static champion knowledge: primary damage type and a short archetype tag.

Unlike win rates/tier lists (which are meta- and patch-dependent and
pulled live from Leaguepedia elsewhere in this project), damage type is a
stable, patch-independent fact -- Xayah is a physical-damage marksman
this patch and was five years ago too. That's why this is hand-curated
here rather than derived from match data: there's no live signal for
"what type of damage does this kit deal," and it changes slowly enough
(only on reworks) that a hardcoded table is the right call, unlike a
counters/tier table which would go stale within weeks.

Coverage is best-effort: the ~140 champions most commonly seen in pro
play. Anything missing falls back to "Unknown" rather than a guess --
extend this table as needed, especially for new releases.

damage_type: "AD" | "AP" | "Mixed" (kit deals meaningful damage of both
types, or commonly itemized either way in pro play)
archetype: short free-text tag, purely descriptive
"""

from __future__ import annotations

CHAMPION_KB: dict[str, dict[str, str]] = {
    # --- Top ---
    "Aatrox": {"damage_type": "AD", "archetype": "Bruiser/Skirmisher"},
    "Ambessa": {"damage_type": "AD", "archetype": "Juggernaut"},
    "Camille": {"damage_type": "AD", "archetype": "Skirmisher/Duelist"},
    "Cho'Gath": {"damage_type": "AP", "archetype": "Tank/Scaling"},
    "Darius": {"damage_type": "AD", "archetype": "Juggernaut"},
    "Fiora": {"damage_type": "AD", "archetype": "Duelist/Split-push"},
    "Gangplank": {"damage_type": "AD", "archetype": "Scaling/Poke"},
    "Garen": {"damage_type": "AD", "archetype": "Juggernaut"},
    "Gnar": {"damage_type": "AD", "archetype": "Poke/Skirmisher"},
    "Gwen": {"damage_type": "AP", "archetype": "Skirmisher"},
    "Illaoi": {"damage_type": "AD", "archetype": "Split-push/Zone control"},
    "Irelia": {"damage_type": "AD", "archetype": "Skirmisher"},
    "Jax": {"damage_type": "Mixed", "archetype": "Skirmisher/Scaling"},
    "Jayce": {"damage_type": "AD", "archetype": "Poke"},
    "Kennen": {"damage_type": "AP", "archetype": "Poke/Engage"},
    "K'Sante": {"damage_type": "AD", "archetype": "Tank/Engage"},
    "Kled": {"damage_type": "AD", "archetype": "Skirmisher/Engage"},
    "Malphite": {"damage_type": "AP", "archetype": "Tank/Engage"},
    "Mordekaiser": {"damage_type": "AP", "archetype": "Duelist"},
    "Nasus": {"damage_type": "AD", "archetype": "Scaling/Split-push"},
    "Olaf": {"damage_type": "AD", "archetype": "Skirmisher"},
    "Ornn": {"damage_type": "AP", "archetype": "Tank/Engage"},
    "Poppy": {"damage_type": "AD", "archetype": "Tank/Peel"},
    "Quinn": {"damage_type": "AD", "archetype": "Split-push/Poke"},
    "Renekton": {"damage_type": "AD", "archetype": "Skirmisher"},
    "Riven": {"damage_type": "AD", "archetype": "Skirmisher"},
    "Rumble": {"damage_type": "AP", "archetype": "Poke/Scaling"},
    "Sett": {"damage_type": "AD", "archetype": "Juggernaut"},
    "Shen": {"damage_type": "Mixed", "archetype": "Tank/Peel"},
    "Singed": {"damage_type": "AP", "archetype": "Tank/Disruption"},
    "Sion": {"damage_type": "AD", "archetype": "Tank/Engage"},
    "Teemo": {"damage_type": "AP", "archetype": "Poke/Zone control"},
    "Trundle": {"damage_type": "AD", "archetype": "Duelist/Anti-tank"},
    "Urgot": {"damage_type": "AD", "archetype": "Zone control"},
    "Volibear": {"damage_type": "Mixed", "archetype": "Juggernaut/Engage"},
    "Yorick": {"damage_type": "AD", "archetype": "Split-push"},
    # --- Jungle ---
    "Amumu": {"damage_type": "AP", "archetype": "Tank/Engage"},
    "Bel'Veth": {"damage_type": "AD", "archetype": "Scaling/Skirmisher"},
    "Briar": {"damage_type": "AD", "archetype": "Skirmisher"},
    "Diana": {"damage_type": "AP", "archetype": "Skirmisher/Engage"},
    "Elise": {"damage_type": "AP", "archetype": "Pick/Skirmisher"},
    "Evelynn": {"damage_type": "AP", "archetype": "Pick/Assassin"},
    "Fiddlesticks": {"damage_type": "AP", "archetype": "Pick/Burst"},
    "Graves": {"damage_type": "AD", "archetype": "Skirmisher/Carry"},
    "Hecarim": {"damage_type": "AD", "archetype": "Engage/Skirmisher"},
    "Ivern": {"damage_type": "AP", "archetype": "Enabler/Enchanter"},
    "Jarvan IV": {"damage_type": "AD", "archetype": "Engage/Skirmisher"},
    "Kayn": {"damage_type": "AD", "archetype": "Skirmisher/Assassin"},
    "Kindred": {"damage_type": "AD", "archetype": "Scaling Carry"},
    "Lee Sin": {"damage_type": "AD", "archetype": "Skirmisher/Pick"},
    "Lillia": {"damage_type": "AP", "archetype": "Poke/Scaling"},
    "Maokai": {"damage_type": "AP", "archetype": "Tank/Engage"},
    "Master Yi": {"damage_type": "AD", "archetype": "Scaling Carry"},
    "Nidalee": {"damage_type": "AP", "archetype": "Poke/Skirmisher"},
    "Nocturne": {"damage_type": "AD", "archetype": "Pick/Skirmisher"},
    "Nunu & Willump": {"damage_type": "AP", "archetype": "Engage/Objective control"},
    "Rammus": {"damage_type": "AP", "archetype": "Tank/Engage"},
    "Rek'Sai": {"damage_type": "AD", "archetype": "Pick/Skirmisher"},
    "Rengar": {"damage_type": "AD", "archetype": "Pick/Assassin"},
    "Sejuani": {"damage_type": "AP", "archetype": "Tank/Engage"},
    "Shyvana": {"damage_type": "Mixed", "archetype": "Scaling/Duelist"},
    "Skarner": {"damage_type": "AD", "archetype": "Engage/Skirmisher"},
    "Udyr": {"damage_type": "Mixed", "archetype": "Skirmisher"},
    "Vi": {"damage_type": "AD", "archetype": "Engage/Pick"},
    "Viego": {"damage_type": "AD", "archetype": "Skirmisher/Carry"},
    "Warwick": {"damage_type": "AD", "archetype": "Skirmisher/Sustain"},
    "Wukong": {"damage_type": "AD", "archetype": "Engage/Skirmisher"},
    "Xin Zhao": {"damage_type": "AD", "archetype": "Engage/Skirmisher"},
    "Zac": {"damage_type": "AP", "archetype": "Tank/Engage"},
    # --- Mid ---
    "Ahri": {"damage_type": "AP", "archetype": "Burst/Poke"},
    "Akali": {"damage_type": "AP", "archetype": "Assassin"},
    "Anivia": {"damage_type": "AP", "archetype": "Zone control/Scaling"},
    "Annie": {"damage_type": "AP", "archetype": "Burst/Engage"},
    "Aurelion Sol": {"damage_type": "AP", "archetype": "Scaling/Zone control"},
    "Aurora": {"damage_type": "AP", "archetype": "Poke/Skirmisher"},
    "Cassiopeia": {"damage_type": "AP", "archetype": "Zone control/Scaling"},
    "Fizz": {"damage_type": "AP", "archetype": "Assassin/Skirmisher"},
    "Hwei": {"damage_type": "AP", "archetype": "Poke/Zone control"},
    "Kassadin": {"damage_type": "AP", "archetype": "Scaling Assassin"},
    "Katarina": {"damage_type": "AP", "archetype": "Assassin/Burst"},
    "LeBlanc": {"damage_type": "AP", "archetype": "Burst/Pick"},
    "Lissandra": {"damage_type": "AP", "archetype": "Pick/Control"},
    "Malzahar": {"damage_type": "AP", "archetype": "Pick/Scaling"},
    "Naafiri": {"damage_type": "AD", "archetype": "Skirmisher/Assassin"},
    "Orianna": {"damage_type": "AP", "archetype": "Poke/Teamfight"},
    "Qiyana": {"damage_type": "AD", "archetype": "Assassin/Skirmisher"},
    "Ryze": {"damage_type": "AP", "archetype": "Scaling/Roam"},
    "Swain": {"damage_type": "AP", "archetype": "Zone control/Teamfight"},
    "Sylas": {"damage_type": "AP", "archetype": "Skirmisher/Flex"},
    "Syndra": {"damage_type": "AP", "archetype": "Burst/Poke"},
    "Taliyah": {"damage_type": "AP", "archetype": "Poke/Roam"},
    "Talon": {"damage_type": "AD", "archetype": "Assassin/Roam"},
    "Twisted Fate": {"damage_type": "AP", "archetype": "Poke/Roam"},
    "Veigar": {"damage_type": "AP", "archetype": "Scaling/Burst"},
    "Vel'Koz": {"damage_type": "AP", "archetype": "Poke/Zone control"},
    "Vex": {"damage_type": "AP", "archetype": "Poke/Burst"},
    "Viktor": {"damage_type": "AP", "archetype": "Scaling/Zone control"},
    "Vladimir": {"damage_type": "AP", "archetype": "Scaling/Sustain"},
    "Xerath": {"damage_type": "AP", "archetype": "Poke/Zone control"},
    "Yasuo": {"damage_type": "AD", "archetype": "Skirmisher/Carry"},
    "Yone": {"damage_type": "Mixed", "archetype": "Skirmisher/Carry"},
    "Zed": {"damage_type": "AD", "archetype": "Assassin"},
    "Zoe": {"damage_type": "AP", "archetype": "Burst/Roam"},
    # --- Bot/ADC ---
    "Aphelios": {"damage_type": "AD", "archetype": "Marksman/Scaling"},
    "Ashe": {"damage_type": "AD", "archetype": "Marksman/Poke"},
    "Caitlyn": {"damage_type": "AD", "archetype": "Marksman/Poke"},
    "Draven": {"damage_type": "AD", "archetype": "Marksman/Snowball"},
    "Ezreal": {"damage_type": "Mixed", "archetype": "Marksman/Poke"},
    "Jhin": {"damage_type": "AD", "archetype": "Marksman/Poke"},
    "Jinx": {"damage_type": "AD", "archetype": "Marksman/Hypercarry"},
    "Kai'Sa": {"damage_type": "Mixed", "archetype": "Marksman/Skirmisher"},
    "Kalista": {"damage_type": "AD", "archetype": "Marksman/Poke"},
    "Kog'Maw": {"damage_type": "Mixed", "archetype": "Marksman/Hypercarry"},
    "Lucian": {"damage_type": "AD", "archetype": "Marksman/Skirmisher"},
    "Miss Fortune": {"damage_type": "AD", "archetype": "Marksman/Teamfight"},
    "Nilah": {"damage_type": "AD", "archetype": "Marksman/Skirmisher"},
    "Samira": {"damage_type": "AD", "archetype": "Marksman/Skirmisher"},
    "Senna": {"damage_type": "Mixed", "archetype": "Marksman/Enchanter-hybrid"},
    "Sivir": {"damage_type": "AD", "archetype": "Marksman/Wave clear"},
    "Smolder": {"damage_type": "AD", "archetype": "Marksman/Scaling"},
    "Tristana": {"damage_type": "AD", "archetype": "Marksman/Skirmisher"},
    "Twitch": {"damage_type": "AD", "archetype": "Marksman/Hypercarry"},
    "Varus": {"damage_type": "AD", "archetype": "Marksman/Poke"},
    "Vayne": {"damage_type": "AD", "archetype": "Marksman/Hypercarry"},
    "Xayah": {"damage_type": "AD", "archetype": "Marksman/Teamfight"},
    "Yunara": {"damage_type": "AD", "archetype": "Marksman"},
    "Zeri": {"damage_type": "AD", "archetype": "Marksman/Skirmisher"},
    "Ziggs": {"damage_type": "AP", "archetype": "Poke/Wave clear"},
    # --- Support ---
    "Alistar": {"damage_type": "AP", "archetype": "Tank/Engage"},
    "Bard": {"damage_type": "AP", "archetype": "Roam/Utility"},
    "Blitzcrank": {"damage_type": "AP", "archetype": "Pick/Engage"},
    "Braum": {"damage_type": "AP", "archetype": "Tank/Peel"},
    "Janna": {"damage_type": "AP", "archetype": "Enchanter/Peel"},
    "Karma": {"damage_type": "AP", "archetype": "Enchanter/Poke"},
    "Leona": {"damage_type": "AP", "archetype": "Tank/Engage"},
    "Lulu": {"damage_type": "AP", "archetype": "Enchanter/Peel"},
    "Milio": {"damage_type": "AP", "archetype": "Enchanter/Peel"},
    "Morgana": {"damage_type": "AP", "archetype": "Pick/Peel"},
    "Nami": {"damage_type": "AP", "archetype": "Enchanter/Poke"},
    "Nautilus": {"damage_type": "AP", "archetype": "Tank/Engage"},
    "Pyke": {"damage_type": "AD", "archetype": "Pick/Assassin"},
    "Rakan": {"damage_type": "AP", "archetype": "Engage/Roam"},
    "Rell": {"damage_type": "AP", "archetype": "Tank/Engage"},
    "Renata Glasc": {"damage_type": "AP", "archetype": "Enchanter/Engage"},
    "Seraphine": {"damage_type": "AP", "archetype": "Poke/Enchanter-hybrid"},
    "Soraka": {"damage_type": "AP", "archetype": "Enchanter/Sustain"},
    "Taric": {"damage_type": "AP", "archetype": "Tank/Peel"},
    "Thresh": {"damage_type": "AP", "archetype": "Pick/Engage"},
    "Xerath (Support)": {"damage_type": "AP", "archetype": "Poke"},
    "Yuumi": {"damage_type": "AP", "archetype": "Enchanter/Attach"},
    "Zilean": {"damage_type": "AP", "archetype": "Enchanter/Utility"},
    "Zyra": {"damage_type": "AP", "archetype": "Poke/Zone control"},
    # --- Flex/multi-role already covered above under their most common role ---
    "Corki": {"damage_type": "Mixed", "archetype": "Poke/Wave clear"},
    "Heimerdinger": {"damage_type": "AP", "archetype": "Zone control/Poke"},
    "Neeko": {"damage_type": "AP", "archetype": "Burst/Flex"},
    "Tahm Kench": {"damage_type": "AP", "archetype": "Tank/Peel"},
}


def get_champion_info(champion: str) -> dict[str, str]:
    return CHAMPION_KB.get(champion, {"damage_type": "Unknown", "archetype": "Unknown"})


def damage_profile(picks: list[str]) -> dict[str, int]:
    """Counts of AD/AP/Mixed/Unknown across a team's 5 picks."""
    counts = {"AD": 0, "AP": 0, "Mixed": 0, "Unknown": 0}
    for champ in picks:
        counts[get_champion_info(champ)["damage_type"]] += 1
    return counts
