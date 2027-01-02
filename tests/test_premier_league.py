"""Premier League support (2027-01-01): team names, credit precedence, wiring."""
from datetime import datetime, timezone

import pytest

from data import odds_quota
from data.odds_api import SPORT_KEYS, OddsAPIClient
from football.espn_client import ESPN_LOOKUP_SLUGS
from football.football_data_api import COMPETITIONS
from football.models import TeamStats
from football.team_names import match_score, teams_match
from predictor.poisson import LEAGUE_AVG_XG, compute_poisson

# football-data.org name -> ESPN / The Odds API name, 2026/27 season
CLUBS = {
    "Arsenal FC": "Arsenal", "Aston Villa FC": "Aston Villa", "AFC Bournemouth": "Bournemouth",
    "Brentford FC": "Brentford", "Brighton & Hove Albion FC": "Brighton and Hove Albion",
    "Chelsea FC": "Chelsea", "Coventry City FC": "Coventry City", "Crystal Palace FC": "Crystal Palace",
    "Everton FC": "Everton", "Fulham FC": "Fulham", "Hull City AFC": "Hull City",
    "Ipswich Town FC": "Ipswich Town", "Leeds United FC": "Leeds United", "Liverpool FC": "Liverpool",
    "Manchester City FC": "Manchester City", "Manchester United FC": "Manchester United",
    "Newcastle United FC": "Newcastle United", "Nottingham Forest FC": "Nottingham Forest",
    "Sunderland AFC": "Sunderland", "Tottenham Hotspur FC": "Tottenham Hotspur",
}


@pytest.mark.parametrize("fd_name", list(CLUBS))
def test_each_club_matches_only_itself(fd_name):
    hits = [other for other in CLUBS.values() if teams_match(fd_name, other)]
    assert hits == [CLUBS[fd_name]]


def test_manchester_utd_spelling():
    assert match_score("Manchester Utd", "Manchester United FC") > 0
    assert match_score("Manchester Utd", "Manchester City FC") == 0


def test_odds_event_lookup_picks_the_right_manchester_club():
    events = [{"home_team": "Manchester City", "away_team": "Arsenal"},
              {"home_team": "Manchester United", "away_team": "Arsenal"}]
    found = OddsAPIClient(api_key="x")._find_event(events, "Manchester United FC", "Arsenal FC")
    assert found is events[1]


def test_premier_league_is_wired():
    assert COMPETITIONS["PL"] == "Premier League"
    assert ESPN_LOOKUP_SLUGS["PL"] == "eng.1"
    assert SPORT_KEYS["PL"] == "soccer_epl"


def test_average_match_reproduces_measured_means():
    avg = LEAGUE_AVG_XG["PL"]
    team = TeamStats(team_name="Avg", competition="PL", xg_pg=1.39, xga_pg=1.39)
    res = compute_poisson(team, team, "PL")
    assert avg == 1.53
    assert abs(res.lambda_home - 1.52) < 0.05 and abs(res.lambda_away - 1.25) < 0.05


# ── credit precedence ──────────────────────────────────────────────────────

class MemoryStore:
    def __init__(self):
        self.state = {}

    def get(self):
        return dict(self.state)

    def put(self, state):
        self.state = dict(state)


@pytest.fixture
def store():
    s = MemoryStore()
    odds_quota.set_store(s)
    yield s
    odds_quota.set_store(None)


JAN = datetime(2027, 1, 1, 12, tzinfo=timezone.utc)
LATE = datetime(2027, 1, 28, 12, tzinfo=timezone.utc)
FEB = datetime(2027, 2, 1, 12, tzinfo=timezone.utc)


def allowed(now):
    return [c for c in odds_quota.PRIORITY if odds_quota.allows(c, now)]


def test_full_month_everyone_is_allowed(store):
    odds_quota.record(491, 9, now=JAN)
    assert allowed(JAN) == ["SA", "CL", "PL", "EL", "ECL"]


@pytest.mark.parametrize("remaining,expected", [
    (350, ["SA", "CL", "PL", "EL"]),
    (250, ["SA", "CL", "PL"]),
    (150, ["SA", "CL"]),
    (50, ["SA"]),
    (0, []),
])
def test_lower_priorities_pause_first(store, remaining, expected):
    odds_quota.record(remaining, 500 - remaining, now=JAN)
    assert allowed(JAN) == expected


def test_reserve_shrinks_near_the_reset(store):
    odds_quota.record(150, 350, now=LATE)
    assert allowed(LATE) == ["SA", "CL", "PL", "EL", "ECL"]


def test_last_months_empty_balance_does_not_block_the_new_month(store):
    odds_quota.record(0, 500, now=LATE)
    assert allowed(FEB) == ["SA", "CL", "PL", "EL", "ECL"]


def test_paused_competition_spends_no_credit(store, monkeypatch):
    odds_quota.record(50, 450)
    client = OddsAPIClient(api_key="x")
    monkeypatch.setattr(client.session, "get", lambda *a, **k: pytest.fail("no HTTP call expected"))
    out = client._request(f"https://api/v4/sports/{SPORT_KEYS['ECL']}/odds", {"markets": "h2h"})
    assert out["reserved"] is True
