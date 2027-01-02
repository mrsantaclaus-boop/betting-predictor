"""
football/team_names.py — Team-name matching shared by every data source.

football-data.org, ESPN and The Odds API all spell clubs differently
("FC Internazionale Milano" / "Internazionale" / "Inter Milan"). Every client
used to carry its own copy of a keyword-intersection heuristic; this module is
the single implementation.
"""

from __future__ import annotations

import re

_STOPWORDS = {
    "fc", "ac", "as", "ss", "sc", "cf", "afc", "us", "usc", "ssc", "acf",
    "united", "city", "sport", "sporting", "club", "calcio", "the", "de",
    "1.", "1907", "1909", "1913",
}

# Same club, different spelling depending on the provider.
_ALIASES = {
    "internazionale": "inter",
    "juve": "juventus",
    "hellas": "verona",
    "milano": "milan",
}

# "United" and "City" are stopwords (too common to identify a club), but they
# are what tells Manchester United from Manchester City: when both names carry
# one of them and they differ, the clubs differ.
_CITY_UNITED = {"united": "united", "utd": "united", "city": "city"}


def clubs_conflict(a: str, b: str) -> bool:
    """True when one name says "United" and the other "City"."""
    def tags(name: str) -> set[str]:
        return {_CITY_UNITED[w] for w in re.sub(r"[^a-z0-9\s]", " ", name.lower()).split() if w in _CITY_UNITED}
    ta, tb = tags(a), tags(b)
    return bool(ta and tb and not ta & tb)

# Words that identify one club so strongly that their presence on one side
# and absence on the other rules the match out, even if other words overlap
# (the Milan derby: "Inter Milan" vs "AC Milan" share "milan").
# La Liga: "Deportivo Alaves" shares the generic word "deportivo" with
# "Deportivo La Coruna", and "RCD Espanyol de Barcelona" shares "barcelona" with
# "FC Barcelona" (found 2026-11-19 checking football-data.org vs ESPN names).
_EXCLUSIVE = {"inter", "espanyol", "alav"}


def keywords(name: str) -> set[str]:
    """Normalised identifying words of a team name (aliases applied)."""
    words = re.sub(r"[^a-z0-9\s]", " ", name.lower()).split()
    return {_ALIASES.get(w, w) for w in words if w not in _STOPWORDS and len(w) > 2}


def match_score(a: str, b: str) -> int:
    """Number of shared identifying keywords; 0 means no match."""
    if not a or not b:
        return 0
    if a.strip().lower() == b.strip().lower():
        return 99
    if clubs_conflict(a, b):
        return 0
    ka, kb = keywords(a), keywords(b)
    for word in _EXCLUSIVE:
        if (word in ka) != (word in kb):
            return 0
    return len(ka & kb)


def teams_match(a: str, b: str) -> bool:
    """True when the two names share at least one identifying keyword."""
    return match_score(a, b) > 0
