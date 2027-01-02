"""
api_server.py — Betting Predictor API server.

Runs on port 5050 (locally) or as the main web service on Render.
Serves the built Vue.js frontend as static files in production.

Endpoints:
  GET  /api/health
  GET  /api/fixtures
  GET  /api/standings/<code>
  GET  /api/odds/<competition_code>
  GET  /api/odds/fixture/<fixture_id>
  GET  /api/news/<home_team>/<away_team>
  POST /api/predict
  GET  /api/predictions
  POST /api/results/sync
  GET  /api/edge
  GET  /api/value-bets
  GET  /api/daily-picks
  POST /api/cache/clear
  DELETE /api/predictions/unplayed
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

# PostgreSQL support (Supabase)
_DATABASE_URL = os.getenv("DATABASE_URL")
if _DATABASE_URL:
    try:
        import psycopg2
        import psycopg2.extras
        _USE_PG = True
    except ImportError:
        _USE_PG = False
else:
    _USE_PG = False

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from dotenv import load_dotenv

load_dotenv()

from football import FootballDataClient, ApiFootballClient, FBrefScraper, EspnClient
from data.odds_api import OddsAPIClient, SPORT_KEYS
from data.news_fetcher import NewsFetcher
from data.cache import get_cache, TTL
from predictor.orchestrator import BettingOrchestrator, USE_LLM

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)

# ── App setup ─────────────────────────────────────────────────────────────────────────

app = Flask(__name__, static_folder="frontend_static", static_url_path="")
# The frontend is served by this same app, so cross-origin access is only
# needed for tooling. ALLOWED_ORIGIN="*" (the default) keeps the old behaviour.
CORS(app, origins=[o.strip() for o in os.getenv("ALLOWED_ORIGIN", "*").split(",") if o.strip()])


def require_admin(fn):
    """
    Protects endpoints that write data or spend API quota. The caller must
    send `X-Admin-Token` equal to the ADMIN_TOKEN env var. When the server
    has no ADMIN_TOKEN configured the endpoint is disabled (503), never open.
    """
    import hmac
    from functools import wraps

    @wraps(fn)
    def wrapper(*args, **kwargs):
        expected = os.getenv("ADMIN_TOKEN", "")
        if not expected:
            return jsonify({"error": "ADMIN_TOKEN is not configured on the server"}), 503
        supplied = request.headers.get("X-Admin-Token", "")
        if not supplied or not hmac.compare_digest(supplied, expected):
            return jsonify({"error": "admin token missing or invalid"}), 401
        return fn(*args, **kwargs)
    return wrapper

_orchestrator: BettingOrchestrator | None = None
_fd_client: FootballDataClient | None = None
_af_client: ApiFootballClient | None = None
_espn_client: EspnClient | None = None
_fbref_client: FBrefScraper | None = None
_odds_client: OddsAPIClient | None = None
_news_fetcher: NewsFetcher | None = None
_cache = get_cache()

_PRED_DB = Path(os.getenv("PRED_DB_PATH", "data/predictions.db"))


def get_orch() -> BettingOrchestrator:
    global _orchestrator
    if _orchestrator is None:
        _orchestrator = BettingOrchestrator()
    return _orchestrator


def get_fd() -> FootballDataClient:
    global _fd_client
    if _fd_client is None:
        _fd_client = FootballDataClient()
    return _fd_client


_AF_CODES: set[str] = set()  # API Football key unavailable; WCQ/BSA now via ESPN


def get_af() -> ApiFootballClient:
    global _af_client
    if _af_client is None:
        _af_client = ApiFootballClient()
    return _af_client


def get_espn() -> EspnClient:
    global _espn_client
    if _espn_client is None:
        _espn_client = EspnClient()
    return _espn_client


def get_fbref() -> FBrefScraper:
    global _fbref_client
    if _fbref_client is None:
        _fbref_client = FBrefScraper()
    return _fbref_client


def get_odds() -> OddsAPIClient:
    global _odds_client
    if _odds_client is None:
        _odds_client = OddsAPIClient()
    return _odds_client


def get_news() -> NewsFetcher:
    global _news_fetcher
    if _news_fetcher is None:
        _news_fetcher = NewsFetcher()
    return _news_fetcher


# ── Predictions DB ──────────────────────────────────────────────────────────────────

def _get_conn():
    """Return a DB connection — PostgreSQL if DATABASE_URL set, else SQLite."""
    if _USE_PG:
        try:
            return psycopg2.connect(_DATABASE_URL, connect_timeout=5)
        except Exception as e:
            logger.warning("PostgreSQL connection failed, falling back to SQLite: %s", e)
    _PRED_DB.parent.mkdir(exist_ok=True)
    return sqlite3.connect(_PRED_DB)


def _is_pg_conn(conn) -> bool:
    return _USE_PG and hasattr(conn, 'cursor')


def _init_pred_db():
    conn = _get_conn()
    if _is_pg_conn(conn):
        with conn:
            with conn.cursor() as cur:
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS predictions (
                        id          SERIAL PRIMARY KEY,
                        fixture_id  INTEGER NOT NULL UNIQUE,
                        match_label TEXT    NOT NULL,
                        competition TEXT    NOT NULL,
                        created_at  TEXT    NOT NULL,
                        data        TEXT    NOT NULL
                    )
                """)
    else:
        with conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS predictions (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    fixture_id  INTEGER NOT NULL UNIQUE,
                    match_label TEXT    NOT NULL,
                    competition TEXT    NOT NULL,
                    created_at  TEXT    NOT NULL,
                    data        TEXT    NOT NULL
                )
            """)


# Initialise DB immediately at import time (works under Gunicorn/Render, not just __main__)
_init_pred_db()


def _save_pred(fixture_id: int, match_label: str, competition: str, data: dict):
    ts = datetime.now(timezone.utc).isoformat()
    raw = json.dumps(data)
    if _USE_PG:
        with _get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO predictions (fixture_id, match_label, competition, created_at, data) "
                    "VALUES (%s,%s,%s,%s,%s) ON CONFLICT (fixture_id) DO UPDATE "
                    "SET match_label=EXCLUDED.match_label, competition=EXCLUDED.competition, "
                    "created_at=EXCLUDED.created_at, data=EXCLUDED.data",
                    (fixture_id, match_label, competition, ts, raw),
                )
    else:
        with _get_conn() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO predictions "
                "(fixture_id, match_label, competition, created_at, data) VALUES (?,?,?,?,?)",
                (fixture_id, match_label, competition, ts, raw),
            )


def _load_preds(limit: int = 100) -> list[dict]:
    """Most recent `limit` predictions (default 100, as the UI expects)."""
    limit = max(1, int(limit))
    if _USE_PG:
        with _get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT fixture_id, match_label, competition, created_at, data "
                    "FROM predictions ORDER BY created_at DESC LIMIT %s",
                    (limit,),
                )
                rows = cur.fetchall()
    else:
        with _get_conn() as conn:
            rows = conn.execute(
                "SELECT fixture_id, match_label, competition, created_at, data "
                "FROM predictions ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
    out = []
    for fid, label, comp, ts, raw in rows:
        entry = json.loads(raw)
        entry.update(fixture_id=fid, match_label=label,
                     competition=comp, created_at=ts)
        out.append(entry)
    return out


def _update_pred_data(fixture_id: int, patch: dict) -> bool:
    if _USE_PG:
        with _get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT data FROM predictions WHERE fixture_id = %s", (fixture_id,))
                row = cur.fetchone()
                if not row:
                    return False
                data = json.loads(row[0])
                data.update(patch)
                cur.execute("UPDATE predictions SET data = %s WHERE fixture_id = %s",
                            (json.dumps(data), fixture_id))
    else:
        with _get_conn() as conn:
            row = conn.execute(
                "SELECT data FROM predictions WHERE fixture_id = ?", (fixture_id,)
            ).fetchone()
            if not row:
                return False
            data = json.loads(row[0])
            data.update(patch)
            conn.execute(
                "UPDATE predictions SET data = ? WHERE fixture_id = ?",
                (json.dumps(data), fixture_id),
            )
    return True


def _load_resolved_preds() -> list[dict]:
    if _USE_PG:
        with _get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT fixture_id, data FROM predictions "
                    "WHERE data::jsonb ? 'outcomes'"
                )
                rows = cur.fetchall()
    else:
        with _get_conn() as conn:
            try:
                rows = conn.execute(
                    "SELECT fixture_id, data FROM predictions "
                    "WHERE json_extract(data, '$.outcomes') IS NOT NULL"
                ).fetchall()
            except sqlite3.OperationalError:
                all_rows = conn.execute(
                    "SELECT fixture_id, data FROM predictions"
                ).fetchall()
                rows = [(fid, raw) for fid, raw in all_rows
                        if "outcomes" in json.loads(raw)]
    out = []
    for fid, raw in rows:
        entry = json.loads(raw)
        entry["fixture_id"] = fid
        out.append(entry)
    return out


def _load_resolved_preds_full() -> list[dict]:
    """Like _load_resolved_preds but includes match_label, competition, created_at columns."""
    if _USE_PG:
        with _get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT fixture_id, match_label, competition, created_at, data "
                    "FROM predictions WHERE data::jsonb ? 'outcomes' "
                    "ORDER BY created_at DESC"
                )
                rows = cur.fetchall()
    else:
        with _get_conn() as conn:
            try:
                rows = conn.execute(
                    "SELECT fixture_id, match_label, competition, created_at, data "
                    "FROM predictions "
                    "WHERE json_extract(data, '$.outcomes') IS NOT NULL "
                    "ORDER BY created_at DESC"
                ).fetchall()
            except sqlite3.OperationalError:
                all_rows = conn.execute(
                    "SELECT fixture_id, match_label, competition, created_at, data "
                    "FROM predictions ORDER BY created_at DESC"
                ).fetchall()
                rows = [(fid, label, comp, ts, raw) for fid, label, comp, ts, raw in all_rows
                        if "outcomes" in json.loads(raw)]
    out = []
    for fid, label, comp, ts, raw in rows:
        entry = json.loads(raw)
        entry.update(fixture_id=fid, match_label=label, competition=comp, created_at=ts)
        out.append(entry)
    return out


def _load_unresolved_preds() -> list[dict]:
    """Load all predictions without a result yet (no LIMIT — needed for full sync)."""
    if _USE_PG:
        with _get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT fixture_id, match_label, competition, created_at, data "
                    "FROM predictions "
                    "WHERE NOT (data::jsonb ? 'result_fetched_at')"
                )
                rows = cur.fetchall()
    else:
        with _get_conn() as conn:
            try:
                rows = conn.execute(
                    "SELECT fixture_id, match_label, competition, created_at, data "
                    "FROM predictions "
                    "WHERE json_extract(data, '$.result_fetched_at') IS NULL"
                ).fetchall()
            except sqlite3.OperationalError:
                all_rows = conn.execute(
                    "SELECT fixture_id, match_label, competition, created_at, data "
                    "FROM predictions"
                ).fetchall()
                rows = [(fid, label, comp, ts, raw) for fid, label, comp, ts, raw in all_rows
                        if "result_fetched_at" not in json.loads(raw)]
    out = []
    for fid, label, comp, ts, raw in rows:
        entry = json.loads(raw)
        entry.update(fixture_id=fid, match_label=label, competition=comp, created_at=ts)
        out.append(entry)
    return out


# ── Outcome helpers ────────────────────────────────────────────────────────────────────

def _compute_outcomes(hs: int, as_: int, corners: dict | None = None,
                       cards: dict | None = None) -> dict:
    """
    Determine which betting markets hit based on final score.
    Pass corners={"home": N, "away": N} to also resolve corner markets.
    Pass cards={"home_yellow": N, "away_yellow": N, "home_red": N, "away_red": N}
    to also resolve card markets.
    """
    total = hs + as_
    outcomes = {
        "home_win":  hs > as_,
        "draw":      hs == as_,
        "away_win":  hs < as_,
        "over_2_5":  total > 2,
        "under_2_5": total <= 2,
        "over_3_5":  total > 3,
        "under_3_5": total <= 3,
        "btts_yes":  hs > 0 and as_ > 0,
        "btts_no":   hs == 0 or as_ == 0,
    }
    if corners and "home" in corners and "away" in corners:
        total_corners = corners["home"] + corners["away"]
        outcomes["over_9_5_corners"]  = total_corners > 9
        outcomes["under_9_5_corners"] = total_corners <= 9
    if cards and {"home_yellow", "away_yellow", "home_red", "away_red"} <= cards.keys():
        total_yellow = cards["home_yellow"] + cards["away_yellow"]
        total_red    = cards["home_red"] + cards["away_red"]
        outcomes["over_3_5_cards"]  = total_yellow > 3
        outcomes["under_3_5_cards"] = total_yellow <= 3
        outcomes["red_card"]        = total_red >= 1
    return outcomes


# Maps market key → consensus odds field name in live_odds.consensus
_ODDS_KEY_MAP: dict[str, str] = {
    "home_win":         "home",
    "draw":             "draw",
    "away_win":         "away",
    "over_2_5":         "over_2_5",
    "under_2_5":        "under_2_5",
    "btts_yes":         "btts_yes",
    "btts_no":          "btts_no",
    # over_3_5/under_3_5, corners, cards have no odds counterpart — always use ai_pct
}

_COUNTERPART: dict[str, str] = {
    "over_2_5":           "under_2_5",    "under_2_5":          "over_2_5",
    "over_3_5":           "under_3_5",    "under_3_5":          "over_3_5",
    "btts_yes":           "btts_no",      "btts_no":            "btts_yes",
    "over_9_5_corners":   "under_9_5_corners", "under_9_5_corners": "over_9_5_corners",
    "over_3_5_cards":     "under_3_5_cards",   "under_3_5_cards":   "over_3_5_cards",
}

MIN_EDGE_PCT = 3.0

# Markets where we can compare model probability against real bookmaker odds.
_VALUE_MARKETS: dict[str, str] = {
    "home_win":  "home_win_pct",
    "draw":      "draw_pct",
    "away_win":  "away_win_pct",
    "over_2_5":  "over_2_5_pct",
    "under_2_5": "under_2_5_pct",
    "btts_yes":  "btts_yes_pct",
    "btts_no":   "btts_no_pct",
}

# Which _VALUE_MARKETS group each market belongs to — used by /api/daily-picks
# to surface the best bet per group per match (e.g. a 1X2 pick alongside a
# goals pick) instead of a single match-wide best that one biased market
# (historically Under 2.5) can crowd out every time.
_MARKET_GROUP: dict[str, str] = {
    "home_win": "result", "draw": "result", "away_win": "result",
    "over_2_5": "goals", "under_2_5": "goals",
    "btts_yes": "btts", "btts_no": "btts",
}

_CONFIDENCE_RANK: dict[str, int] = {"low": 0, "medium": 1, "high": 2}

_RESULT_MARKETS = {"home_win", "draw", "away_win"}
OVERCONFIDENCE_RATIO_THRESHOLD = 1.8


def _overconfidence_flag(market_key: str, model_pct: float, implied_pct: float) -> dict:
    """
    Flags a 1X2 (result) pick where the model's probability is far above
    what the market implies -- the lopsided-match overconfidence diagnosed
    repeatedly this season (SHRINKAGE_WEIGHT cut 8->6->4) that the shrinkage
    tuning only partially corrected. Confirmed live on the 2026-11-03 CL
    slate: the three result picks at ratio >= threshold (Stuttgart 2.07x,
    Aston Villa 3.6x, Roma 1.81x away wins) all lost, while every goals/BTTS
    pick that day performed close to its historical norm. Informational
    only -- it doesn't filter the pick out, just flags it for the reader.
    """
    if market_key not in _RESULT_MARKETS or not implied_pct:
        return {}
    ratio = round(model_pct / implied_pct, 2)
    return {
        "model_market_ratio": ratio,
        "overconfidence_warning": ratio >= OVERCONFIDENCE_RATIO_THRESHOLD,
    }


def _is_today_utc(iso_date: str | None) -> bool:
    """True if iso_date falls on today's date in UTC (football-data.org timestamps are UTC)."""
    if not iso_date:
        return False
    try:
        dt = datetime.fromisoformat(iso_date.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).date() == datetime.now(timezone.utc).date()
    except (ValueError, TypeError):
        return False


def _kickoff_of(p: dict) -> datetime | None:
    """
    Kickoff time of a stored prediction (UTC-aware) or None.
    Newer records carry `match_date`; older ones only have the odds'
    `commence_time` or the dd/mm/yyyy date inside the `match` label.
    """
    raw = p.get("match_date") or p.get("live_odds", {}).get("commence_time")
    if raw:
        try:
            dt = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        except (ValueError, TypeError):
            pass
    import re
    m = re.search(r"(\d{2})/(\d{2})/(\d{4})", p.get("match", "") or "")
    if m:
        d, mo, y = (int(x) for x in m.groups())
        try:
            return datetime(y, mo, d, 23, 59, tzinfo=timezone.utc)
        except ValueError:
            return None
    return None


def _has_kicked_off(p: dict) -> bool:
    """True when the match has (very likely) already started."""
    ko = _kickoff_of(p)
    return bool(ko) and ko <= datetime.now(timezone.utc)


def _odds_age_label(fetched_at: str | None) -> str:
    """Return human-readable age like '2h ago', empty string if unknown."""
    if not fetched_at:
        return ""
    try:
        dt = datetime.fromisoformat(fetched_at)
        age_s = (datetime.now(timezone.utc) - dt).total_seconds()
        if age_s < 3600:
            return f"{int(age_s // 60)}m ago"
        return f"{age_s / 3600:.1f}h ago"
    except (ValueError, TypeError):
        return ""


def _is_odds_stale(fetched_at: str | None, warn_hours: int = 12) -> bool:
    """Return True if odds are older than warn_hours or timestamp is absent."""
    if not fetched_at:
        return True
    try:
        dt = datetime.fromisoformat(fetched_at)
        return (datetime.now(timezone.utc) - dt).total_seconds() > warn_hours * 3600
    except (ValueError, TypeError):
        return True

_MARKET_LABELS: dict[str, str] = {
    "home_win": "Home Win", "draw": "Draw", "away_win": "Away Win",
    "over_2_5": "Over 2.5", "under_2_5": "Under 2.5",
    "over_3_5": "Over 3.5", "under_3_5": "Under 3.5",
    "btts_yes": "BTTS Yes", "btts_no": "BTTS No",
    "over_9_5_corners": "Corners +9.5", "under_9_5_corners": "Corners -9.5",
    "over_3_5_cards": "Cards +3.5", "under_3_5_cards": "Cards -3.5",
    "red_card": "Red Card",
}


def _implied_pct(market_key: str, consensus: dict, ai_pct: float) -> float:
    """
    Convert decimal odds to an implied probability (de-vigged).
    Falls back to ai_pct if odds are absent or zero.
    """
    odds_key = _ODDS_KEY_MAP.get(market_key)
    if not odds_key or not consensus:
        return ai_pct

    price = consensus.get(odds_key, 0)
    if not price or price <= 1.0:
        return ai_pct

    # 1X2 — three-way de-vig
    if market_key in ("home_win", "draw", "away_win"):
        home_p = 1 / consensus["home"] if consensus.get("home") else 0
        draw_p = 1 / consensus["draw"] if consensus.get("draw") else 0
        away_p = 1 / consensus["away"] if consensus.get("away") else 0
        total_raw = home_p + draw_p + away_p
        if total_raw == 0:
            return ai_pct
        return round(1 / price / total_raw * 100, 1)

    # Paired markets — two-way de-vig
    counter_key = _COUNTERPART.get(market_key)
    if counter_key:
        counter_odds_key = _ODDS_KEY_MAP.get(counter_key, "")
        counter_price = consensus.get(counter_odds_key, 0)
        if counter_price and counter_price > 1.0:
            raw_this = 1 / price
            raw_counter = 1 / counter_price
            return round(raw_this / (raw_this + raw_counter) * 100, 1)

    return round(1 / price * 100, 1)


def _market_implied_pct(market_key: str, consensus: dict | None) -> float | None:
    """
    De-vigged implied probability from REAL bookmaker odds, or None.

    Unlike _implied_pct there is no fallback to the model's own probability:
    /api/edge used to mix "market vs reality" (matches with odds) with
    "model vs reality" (no odds: Brasileirao, over/under 3.5, corners, cards),
    which made the market-error column unreadable. 18/11/2026.
    """
    sentinel = -1.0
    v = _implied_pct(market_key, consensus or {}, sentinel)
    return None if v == sentinel else v


def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float] | tuple[None, None]:
    """Wilson score interval for k successes in n trials, in percent (0-100)."""
    if n <= 0:
        return (None, None)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / den
    return (round(max(0.0, centre - half) * 100, 1), round(min(1.0, centre + half) * 100, 1))


def _model_version() -> dict:
    """What produced a prediction: deploy commit + the knobs that change the numbers."""
    try:
        from predictor.shrinkage import SHRINKAGE_WEIGHT as _sw
    except Exception:  # pragma: no cover - defensive
        _sw = None
    return {
        "commit": (os.getenv("RENDER_GIT_COMMIT") or "")[:7] or "local",
        "llm": USE_LLM,
        "llm_model": os.getenv("LLM_MODEL_NAME", "openai/gpt-oss-120b") if USE_LLM else None,
        "swarm": os.getenv("SWARM_ENABLED", "true").strip().lower() in ("1", "true", "yes"),
        "llm_weights": {k: os.getenv(k) for k in ("LLM_WEIGHT_1X2", "LLM_WEIGHT_GOALS", "LLM_WEIGHT_BTTS") if os.getenv(k)},
        "shrinkage": _sw,
    }


def _simulate_ledger(preds: list[dict], min_edge: float = MIN_EDGE_PCT) -> dict:
    """
    Flat-stake book: 1 unit on every market where the model beat the odds
    stored AT PREDICTION TIME by >= min_edge points (the same rule as
    /api/value-bets), settled on the real outcome. Uses only real odds.

    Returns totals overall, by market and by competition, each with bets,
    wins, staked, profit, ROI %, hit rate, its Wilson interval, average odds,
    the break-even hit rate, a ±1.96·σ band on ROI, and — when a closing
    price was stored — the average closing-line value (CLV).
    """
    def _empty():
        return {"bets": 0, "wins": 0, "profit": 0.0, "odds_sum": 0.0, "inv_odds_sum": 0.0, "profits": [], "clv": []}

    total = _empty()
    by_market: dict[str, dict] = {}
    by_comp: dict[str, dict] = {}
    recent: list[dict] = []

    for p in preds:
        outcomes = p.get("outcomes") or {}
        consensus = (p.get("live_odds") or {}).get("consensus") or {}
        if not outcomes or not consensus:
            continue
        closing = (p.get("closing_odds") or {}).get("consensus") or {}
        code = p.get("competition_code") or _COMP_NAME_TO_CODE.get(p.get("competition", ""), "?")
        for mkt_key, pred_field in _VALUE_MARKETS.items():
            hit = outcomes.get(mkt_key)
            model_pct = p.get(pred_field) or 0.0
            odds_key = _ODDS_KEY_MAP.get(mkt_key)
            price = consensus.get(odds_key) if odds_key else None
            if hit is None or not model_pct or not price or price <= 1.0:
                continue
            implied = _market_implied_pct(mkt_key, consensus)
            if implied is None or model_pct - implied < min_edge:
                continue
            profit = (price - 1.0) if hit else -1.0
            close_price = closing.get(odds_key) if odds_key else None
            clv = round((price / close_price - 1.0) * 100, 2) if close_price and close_price > 1.0 else None
            for bucket in (total, by_market.setdefault(mkt_key, _empty()), by_comp.setdefault(code, _empty())):
                bucket["bets"] += 1
                bucket["wins"] += 1 if hit else 0
                bucket["profit"] += profit
                bucket["odds_sum"] += price
                bucket["inv_odds_sum"] += 1.0 / price
                bucket["profits"].append(profit)
                if clv is not None:
                    bucket["clv"].append(clv)
            recent.append({
                "fixture_id": p.get("fixture_id"), "match_label": p.get("match_label", ""),
                "competition_code": code, "created_at": p.get("created_at"),
                "market_key": mkt_key, "market": _MARKET_LABELS.get(mkt_key, mkt_key),
                "model_pct": round(model_pct, 1), "implied_pct": implied,
                "edge": round(model_pct - implied, 1), "odds": price, "won": bool(hit),
                "profit": round(profit, 2), "closing_odds": close_price, "clv_pct": clv,
            })

    def _fmt(b: dict) -> dict:
        n = b["bets"]
        if n == 0:
            return {"bets": 0, "wins": 0, "staked": 0, "profit": 0.0, "roi_pct": None,
                    "hit_pct": None, "hit_low": None, "hit_high": None, "avg_odds": None,
                    "breakeven_pct": None, "roi_low": None, "roi_high": None,
                    "clv_n": 0, "avg_clv_pct": None}
        mean = b["profit"] / n
        var = sum((x - mean) ** 2 for x in b["profits"]) / (n - 1) if n > 1 else 0.0
        half = 1.96 * (var / n) ** 0.5
        lo, hi = _wilson(b["wins"], n)
        avg_odds = b["odds_sum"] / n
        return {
            "bets": n, "wins": b["wins"], "staked": n, "profit": round(b["profit"], 2),
            "roi_pct": round(mean * 100, 1),
            "roi_low": round((mean - half) * 100, 1), "roi_high": round((mean + half) * 100, 1),
            "hit_pct": round(b["wins"] / n * 100, 1), "hit_low": lo, "hit_high": hi,
            # the average chance the bookmakers gave these bets (raw 1/odds): the hit rate to beat
            "avg_odds": round(avg_odds, 2), "breakeven_pct": round(b["inv_odds_sum"] / n * 100, 1),
            "clv_n": len(b["clv"]),
            "avg_clv_pct": round(sum(b["clv"]) / len(b["clv"]), 2) if b["clv"] else None,
        }

    recent.sort(key=lambda r: r.get("created_at") or "", reverse=True)
    return {
        "min_edge": min_edge,
        "total": _fmt(total),
        "by_market": {k: _fmt(v) for k, v in by_market.items()},
        "by_competition": {k: _fmt(v) for k, v in by_comp.items()},
        "recent": recent[:30],
    }


# ── Helpers ─────────────────────────────────────────────────────────────────────────────

def _fixture_list():
    def fetch():
        orch = get_orch()
        fixtures = orch.get_upcoming_fixtures()
        return [
            {
                "fixture_id": f.fixture_id,
                "competition": f.competition,
                "competition_code": f.competition_code,
                "home_team": f.home_team,
                "home_team_id": f.home_team_id,
                "away_team": f.away_team,
                "away_team_id": f.away_team_id,
                "match_date": f.match_date.isoformat(),
                "matchday": f.matchday,
                "stage": f.stage,
                "status": f.status,
                "is_neutral": f.is_neutral,
            }
            for f in fixtures
        ]
    return _cache.get_or_fetch("fixtures:all", fetch, TTL["fixtures"])


# ── Routes ────────────────────────────────────────────────────────────────────────────

@app.route("/api/health")
def health():
    import os as _os
    # Whole table, not just the UI page of 100
    try:
        preds = _load_preds(limit=100000)
        total_preds = len(preds)
        resolved = sum(1 for p in preds if p.get("result_fetched_at"))
        with_odds = sum(1 for p in preds if p.get("live_odds", {}).get("consensus"))
    except Exception:
        total_preds = resolved = with_odds = 0

    return jsonify({
        "status": "ok",
        "time": datetime.now(timezone.utc).isoformat(),
        "odds_quota": get_odds().quota_remaining,
        "llm_enabled": USE_LLM,
        "admin_configured": bool(_os.getenv("ADMIN_TOKEN")),
        "predictions": {
            "total": total_preds,
            "resolved": resolved,
            "with_odds": with_odds,
        },
    })


@app.route("/api/fixtures")
def fixtures():
    try:
        data = _fixture_list() or []
        return jsonify(data)
    except Exception as e:
        logger.exception("fixtures error")
        return jsonify({"error": str(e)}), 500


_ALL_COMP_CODES = {"SA", "PL", "PD", "SB", "CL", "EL", "ECL", "USC", "WC", "WCQE", "WCQA", "WCQC", "WCQAS", "WCQAF", "BSA"}


@app.route("/api/standings/<competition_code>")
def standings(competition_code: str):
    VALID = _ALL_COMP_CODES
    if competition_code not in VALID:
        return jsonify({"error": f"Unknown competition: {competition_code}"}), 400

    def fetch():
        client = get_af() if competition_code in _AF_CODES else get_fd()
        rows = client.get_standings(competition_code)
        # football-data.org's free tier leaves `form` empty: derive it from results.
        if rows and not any(r.form for r in rows) and hasattr(client, "get_standings_form"):
            try:
                forms = client.get_standings_form(competition_code)
                for r in rows:
                    r.form = forms.get(r.team_id, "")
            except Exception as e:
                logger.warning("standings form unavailable for %s: %s", competition_code, e)
        return [r.model_dump() for r in rows]

    try:
        data = _cache.get_or_fetch(
            f"standings:{competition_code}", fetch, TTL["standings"]
        )
        return jsonify(data or [])
    except Exception as e:
        logger.exception("standings error")
        return jsonify({"error": str(e)}), 500


@app.route("/api/odds/quota")
def odds_quota_status():
    """The Odds API credit state (public, no secrets): remaining, used, reset
    date, daily allowance, status ok/low/exhausted/unknown. Watched by Fedor."""
    from data import odds_quota
    return jsonify(odds_quota.summary())


@app.route("/api/odds/sports")
@require_admin
def odds_sports():
    """Diagnostic: list the sport keys The Odds API currently recognizes.

    Used to verify/correct the SPORT_KEYS mapping in data/odds_api.py
    against the provider's actual naming instead of guessing at it.
    """
    if not os.getenv("ODDS_API_KEY"):
        return jsonify({"error": "ODDS_API_KEY not configured"}), 503
    return jsonify(get_odds().list_sports())


@app.route("/api/odds/probe/<competition_code>/<event_id>")
@require_admin
def odds_probe(competition_code: str, event_id: str):
    """Diagnostic: raw per-event odds request for arbitrary market keys.

    ?markets=corners,cards (comma-separated) — used to check live whether
    a market exists on the provider at all, rather than guessing.
    """
    if not os.getenv("ODDS_API_KEY"):
        return jsonify({"error": "ODDS_API_KEY not configured"}), 503
    markets = [m.strip() for m in request.args.get("markets", "").split(",") if m.strip()]
    if not markets:
        return jsonify({"error": "Pass ?markets=key1,key2"}), 400
    regions = request.args.get("regions", "eu")
    return jsonify(get_odds().probe_event_markets(competition_code, event_id, markets, regions))


@app.route("/api/odds/<competition_code>")
def odds_by_competition(competition_code: str):
    """All live odds for a competition."""
    VALID = _ALL_COMP_CODES
    if competition_code not in VALID:
        return jsonify({"error": f"Unknown competition: {competition_code}"}), 400
    if not os.getenv("ODDS_API_KEY"):
        return jsonify({"error": "ODDS_API_KEY not configured"}), 503

    def fetch():
        return get_odds().get_all_odds(competition_code)

    try:
        data = _cache.get_or_fetch(
            f"odds:{competition_code}", fetch, TTL["odds"]
        )
        return jsonify(data or [])
    except Exception as e:
        logger.exception("odds error")
        return jsonify({"error": str(e)}), 500


@app.route("/api/odds/fixture/<int:fixture_id>")
def odds_for_fixture(fixture_id: int):
    """Live odds for a specific fixture."""
    cache_key = f"odds:fixture:{fixture_id}"
    cached = _cache.get(cache_key)
    if cached:
        return jsonify(cached)

    # Find fixture
    fixture_data = next(
        (f for f in (_fixture_list() or []) if f["fixture_id"] == fixture_id),
        None,
    )
    if not fixture_data:
        return jsonify({"error": "Fixture not found"}), 404

    if not os.getenv("ODDS_API_KEY"):
        return jsonify({"error": "ODDS_API_KEY not configured"}), 503

    try:
        result = get_odds().get_fixture_odds(
            fixture_data["competition_code"],
            fixture_data["home_team"],
            fixture_data["away_team"],
        )
        if "error" not in result:
            _cache.set(cache_key, result, TTL["odds"])
        return jsonify(result)
    except Exception as e:
        logger.exception("fixture odds error")
        return jsonify({"error": str(e)}), 500


@app.route("/api/news/<path:teams>")
def news(teams: str):
    """
    News for a match. URL: /api/news/HomeTeam/AwayTeam
    or /api/news/TeamName for single team.
    """
    parts = [p.strip() for p in teams.split("/") if p.strip()]
    home = parts[0] if parts else ""
    away = parts[1] if len(parts) > 1 else ""
    competition = request.args.get("competition", "")

    cache_key = f"news:{home}:{away}"
    cached = _cache.get(cache_key)
    if cached:
        return jsonify(cached)

    try:
        if away:
            articles = get_news().get_match_news(home, away, competition)
        else:
            articles = get_news().get_team_news(home)
        _cache.set(cache_key, articles, TTL["news"])
        return jsonify(articles)
    except Exception as e:
        logger.exception("news error")
        return jsonify({"error": str(e)}), 500


@app.route("/api/predict", methods=["POST"])
def predict():
    body = request.get_json(force=True, silent=True) or {}
    fixture_id = body.get("fixture_id")
    if not fixture_id:
        return jsonify({"error": "fixture_id required"}), 400

    fixture_data = next(
        (f for f in (_fixture_list() or []) if f["fixture_id"] == fixture_id),
        None,
    )
    if not fixture_data:
        return jsonify({"error": f"Fixture {fixture_id} not found"}), 404

    try:
        from football.models import Fixture
        from datetime import datetime as dt
        fixture = Fixture(
            fixture_id=fixture_data["fixture_id"],
            competition=fixture_data["competition"],
            competition_code=fixture_data["competition_code"],
            home_team=fixture_data["home_team"],
            home_team_id=fixture_data["home_team_id"],
            away_team=fixture_data["away_team"],
            away_team_id=fixture_data["away_team_id"],
            match_date=dt.fromisoformat(fixture_data["match_date"]),
            matchday=fixture_data.get("matchday"),
            stage=fixture_data.get("stage"),
            status=fixture_data.get("status", "SCHEDULED"),
            is_neutral=fixture_data.get("is_neutral", False),
        )

        prediction = get_orch().predict_fixture(fixture)
        data = prediction.to_dict()
        data["competition_code"] = fixture.competition_code  # stored for per-competition analysis
        data["match_date"] = fixture.match_date.isoformat()   # lets value-bets/daily-picks skip played matches
        # Fetch odds first so they are persisted alongside the prediction
        try:
            if os.getenv("ODDS_API_KEY"):
                odds = get_odds().get_fixture_odds(
                    fixture.competition_code,
                    fixture.home_team,
                    fixture.away_team,
                )
                data["live_odds"] = odds
                data["odds_fetched_at"] = datetime.now(timezone.utc).isoformat()
        except Exception:
            pass
        data["model_version"] = _model_version()
        _save_pred(
            fixture_id,
            f"{fixture.home_team} vs {fixture.away_team}",
            fixture.competition,
            data,
        )
        return jsonify(data)
    except Exception as e:
        logger.exception("predict error")
        return jsonify({"error": str(e)}), 500


@app.route("/api/predictions")
def list_predictions():
    """Most recent predictions. `?limit=` (default 100, max 1000)."""
    try:
        limit = min(1000, max(1, int(request.args.get("limit", 100))))
    except (TypeError, ValueError):
        limit = 100
    try:
        return jsonify(_load_preds(limit=limit))
    except Exception as e:
        return jsonify({"error": str(e)}), 500


_ESPN_SYNC_CODES: frozenset[str] = frozenset({"EL", "ECL", "BSA", "WC", "WCQA", "WCQC", "WCQAS", "WCQAF"})

# Older records stored only the competition name; map it back to a code.
_COMP_NAME_TO_CODE: dict[str, str] = {
    "Serie A": "SA", "Serie B": "SB", "La Liga": "PD", "Premier League": "PL", "Champions League": "CL",
    "UEFA Europa League": "EL", "UEFA Conference League": "ECL",
    "UEFA Super Cup": "USC", "FIFA World Cup": "WC",
    "WCQ Europe": "WCQE", "WCQ Americas": "WCQA", "WCQ CONCACAF": "WCQC",
    "WCQ Asia": "WCQAS", "WCQ Africa": "WCQAF", "Brasileirao Serie A": "BSA",
    "WCQ CONMEBOL": "WCQA",
}


def _comp_code_of(p: dict) -> str:
    return p.get("competition_code") or _COMP_NAME_TO_CODE.get(p.get("competition", ""), "")


@app.route("/api/results/sync", methods=["POST"])
def results_sync():
    """
    Fetch final scores (and corner counts if API_FOOTBALL_KEY is set)
    for all unresolved predictions and record outcomes.
    Idempotent — already-resolved predictions are skipped.
    Routes ESPN-sourced competitions (WC, BSA, EL, ECL, WCQ*) to the ESPN
    client since their fixture IDs are ESPN event IDs, not football-data.org IDs.
    """
    preds = _load_unresolved_preds()
    updated = []
    skipped = 0
    errors = []

    for p in preds:
        fid = p["fixture_id"]
        comp_code = _comp_code_of(p)

        try:
            if comp_code in _ESPN_SYNC_CODES:
                fixture = get_espn().get_match_result(fid, comp_code)
            else:
                fixture = get_fd().get_match_result(fid)
        except Exception as e:
            logger.warning("Could not fetch result for %d: %s", fid, e)
            errors.append({"fixture_id": fid, "error": str(e)})
            continue

        if fixture is None:
            skipped += 1
            continue

        hs, as_ = fixture.home_score, fixture.away_score
        if hs is None or as_ is None:
            skipped += 1
            continue

        corners, cards, referee = _fetch_match_stats(fixture, comp_code, fid)

        outcomes = _compute_outcomes(hs, as_, corners or None, cards or None)
        patch = {
            "actual_score": {"home": hs, "away": as_},
            "outcomes": outcomes,
            "result_fetched_at": datetime.now(timezone.utc).isoformat(),
        }
        if corners:
            patch["corner_stats"] = corners  # store raw counts for reference
        if cards:
            patch["card_stats"] = cards  # store raw counts for reference
        if referee:
            patch["referee_actual"] = referee

        _update_pred_data(fid, patch)
        updated.append({
            "fixture_id": fid,
            "score": f"{hs}-{as_}",
            "corners": f"{corners.get('home','?')}-{corners.get('away','?')}" if corners else None,
            "cards": (f"{cards.get('home_yellow','?')}-{cards.get('away_yellow','?')}Y"
                      if cards else None),
        })

    return jsonify({
        "updated": updated,
        "skipped_count": skipped,
        "errors": errors,
    })


def _fetch_match_stats(fixture, comp_code: str, fid: int) -> tuple[dict, dict, str]:
    """
    Corners, cards and referee for a finished fixture.
    Primary source: ESPN summary (all competitions, no key). For ESPN-sourced
    competitions the fixture id is the ESPN event id; for football-data.org
    ones the event is located by kickoff date + team names.
    Fallback: FBref match report (often 403 — best effort only).
    Returns ({}, {}, "") when nothing is available.
    """
    corners: dict = {}
    cards: dict = {}
    referee = ""
    try:
        stats = get_espn().get_match_stats(
            comp_code,
            fixture.home_team,
            fixture.away_team,
            kickoff=fixture.match_date,
            espn_event_id=fid if comp_code in _ESPN_SYNC_CODES else None,
        )
        if stats and stats.get("finished"):
            from football.espn_client import stats_to_outcome_inputs
            corners, cards = stats_to_outcome_inputs(stats)
            referee = stats.get("referee") or ""
    except Exception as e:
        logger.warning("ESPN match stats failed for %d: %s", fid, e)

    if not corners and not cards:
        try:
            date_str = fixture.match_date.strftime("%Y-%m-%d")
            corners, cards = get_fbref().get_match_corners_and_cards(
                comp_code, fixture.home_team, fixture.away_team, date_str,
            )
        except Exception as e:
            logger.debug("FBref corner/card fallback skipped for %d: %s", fid, e)
    return corners, cards, referee


@app.route("/api/results/backfill-stats", methods=["POST"])
@require_admin
def results_backfill_stats():
    """
    Complete corner/card outcomes for predictions that were resolved before
    ESPN match stats existed (they have a score but no corner_stats/card_stats).
    Idempotent. `?limit=` caps the number of matches processed per call
    (default 40) so a run stays well inside request timeouts.
    """
    try:
        limit = max(1, int(request.args.get("limit", 40)))
    except (TypeError, ValueError):
        limit = 40

    from datetime import datetime as _dt
    from football.models import Fixture as _Fixture

    candidates = [
        p for p in _load_resolved_preds_full()
        if p.get("actual_score") and not (p.get("corner_stats") and p.get("card_stats"))
        and not p.get("stats_backfill_failed_at")
    ]
    updated, failed = [], []
    for p in candidates[:limit]:
        fid = p["fixture_id"]
        comp_code = _comp_code_of(p)
        kickoff = _kickoff_of(p)
        label = p.get("match_label") or ""
        home, _, away = label.partition(" vs ")
        if not (comp_code and kickoff and home and away):
            failed.append({"fixture_id": fid, "reason": "missing competition/date/teams"})
            _update_pred_data(fid, {"stats_backfill_failed_at": _dt.now(timezone.utc).isoformat()})
            continue
        fixture = _Fixture(
            fixture_id=fid, competition=p.get("competition", ""), competition_code=comp_code,
            home_team=home.strip(), home_team_id=0, away_team=away.strip(), away_team_id=0,
            match_date=kickoff, status="FINISHED",
        )
        corners, cards, referee = _fetch_match_stats(fixture, comp_code, fid)
        if not corners and not cards:
            failed.append({"fixture_id": fid, "reason": "no stats found"})
            _update_pred_data(fid, {"stats_backfill_failed_at": _dt.now(timezone.utc).isoformat()})
            continue
        hs, as_ = p["actual_score"]["home"], p["actual_score"]["away"]
        patch = {"outcomes": _compute_outcomes(hs, as_, corners or None, cards or None)}
        if corners:
            patch["corner_stats"] = corners
        if cards:
            patch["card_stats"] = cards
        if referee:
            patch["referee_actual"] = referee
        _update_pred_data(fid, patch)
        updated.append({"fixture_id": fid, "match": label,
                        "corners": corners or None, "cards": cards or None})

    return jsonify({
        "updated": updated,
        "failed": failed,
        "remaining": max(0, len(candidates) - limit),
    })


@app.route("/api/value-bets")
def value_bets():
    """
    Returns upcoming (unresolved) predictions with at least one market where
    model_pct - implied_pct >= MIN_EDGE_PCT (odds-backed markets only).
    Sorted by best edge descending.
    """
    preds = _load_preds()

    results = []
    for p in preds:
        if p.get("result_fetched_at") or _has_kicked_off(p):
            continue
        consensus = p.get("live_odds", {}).get("consensus", {})
        if not consensus:
            continue

        bets = []
        for mkt_key, pred_field in _VALUE_MARKETS.items():
            model_pct = p.get(pred_field, 0.0)
            if not model_pct:
                continue
            odds_key = _ODDS_KEY_MAP.get(mkt_key)
            if not odds_key:
                continue
            price = consensus.get(odds_key, 0)
            if not price or price <= 1.0:
                continue
            implied = _implied_pct(mkt_key, consensus, model_pct)
            edge = round(model_pct - implied, 1)
            if edge >= MIN_EDGE_PCT:
                bets.append({
                    "market_key": mkt_key,
                    "market":     _MARKET_LABELS.get(mkt_key, mkt_key),
                    "model_pct":  round(model_pct, 1),
                    "implied_pct": implied,
                    "edge":       edge,
                    "odds":       price,
                    **_overconfidence_flag(mkt_key, model_pct, implied),
                })

        if bets:
            bets.sort(key=lambda x: x["edge"], reverse=True)
            fetched_at = p.get("odds_fetched_at")
            results.append({
                "fixture_id":    p["fixture_id"],
                "match_label":   p.get("match_label", ""),
                "competition":   p.get("competition", ""),
                "odds_fetched_at": fetched_at,
                "odds_age":      _odds_age_label(fetched_at),
                "odds_stale":    _is_odds_stale(fetched_at),
                "bets":          bets,
            })

    results.sort(key=lambda x: max(b["edge"] for b in x["bets"]), reverse=True)
    return jsonify(results)


@app.route("/api/daily-picks")
def daily_picks():
    """
    Autonomous daily shortlist, restricted to TODAY's fixtures only, filtered by
    edge (>= MIN_EDGE_PCT) and model confidence (predictions marked "low"
    confidence are excluded even if the edge looks good).

    Returns the best bet per market GROUP per match (result/1X2, goals,
    btts) rather than a single match-wide best — otherwise one
    consistently-inflated-edge group (historically Under 2.5) crowds out
    every other market for every match, and e.g. 1X2 never surfaces even
    when it has real value. A single match can therefore contribute more
    than one pick. Ranked by edge desc, then confidence desc. Capped by
    `limit` (default 5) across the whole list, not per match.
    """
    try:
        limit = max(1, int(request.args.get("limit", 5)))
    except (TypeError, ValueError):
        limit = 5

    todays_fixture_ids = {
        f["fixture_id"] for f in (_fixture_list() or [])
        if _is_today_utc(f.get("match_date"))
    }

    preds = _load_preds()
    picks = []
    for p in preds:
        if p.get("result_fetched_at") or _has_kicked_off(p):
            continue
        if p["fixture_id"] not in todays_fixture_ids:
            continue

        confidence = str(p.get("confidence") or "medium").lower()
        if _CONFIDENCE_RANK.get(confidence, 1) < _CONFIDENCE_RANK["medium"]:
            continue  # skip low-confidence predictions regardless of edge

        consensus = p.get("live_odds", {}).get("consensus", {})
        if not consensus:
            continue

        best_bet_by_group: dict[str, dict] = {}
        for mkt_key, pred_field in _VALUE_MARKETS.items():
            model_pct = p.get(pred_field, 0.0)
            if not model_pct:
                continue
            odds_key = _ODDS_KEY_MAP.get(mkt_key)
            if not odds_key:
                continue
            price = consensus.get(odds_key, 0)
            if not price or price <= 1.0:
                continue
            implied = _implied_pct(mkt_key, consensus, model_pct)
            edge = round(model_pct - implied, 1)
            if edge < MIN_EDGE_PCT:
                continue
            group = _MARKET_GROUP.get(mkt_key, mkt_key)
            current_best = best_bet_by_group.get(group)
            if current_best is None or edge > current_best["edge"]:
                best_bet_by_group[group] = {
                    "market_key":  mkt_key,
                    "market":      _MARKET_LABELS.get(mkt_key, mkt_key),
                    "model_pct":   round(model_pct, 1),
                    "implied_pct": implied,
                    "edge":        edge,
                    "odds":        price,
                    **_overconfidence_flag(mkt_key, model_pct, implied),
                }

        if best_bet_by_group:
            fetched_at = p.get("odds_fetched_at")
            for bet in best_bet_by_group.values():
                picks.append({
                    "fixture_id":      p["fixture_id"],
                    "match_label":     p.get("match_label", ""),
                    "competition":     p.get("competition", ""),
                    "confidence":      confidence,
                    "odds_age":        _odds_age_label(fetched_at),
                    "odds_stale":      _is_odds_stale(fetched_at),
                    "bet":             bet,
                })

    picks.sort(key=lambda c: (c["bet"]["edge"], _CONFIDENCE_RANK.get(c["confidence"], 1)), reverse=True)
    return jsonify(picks[:limit])


@app.route("/api/edge")
def edge_stats():
    """
    Returns per-market edge stats across all resolved predictions.
    Edge = actual_pct - implied_pct.
    implied_pct is derived from live_odds consensus (de-vigged), or AI prediction % if no odds.
    """
    resolved = _load_resolved_preds()

    # market_key → (ai_pred_field, outcome_key)
    MARKET_MAP = {
        "home_win":           ("home_win_pct",           "home_win"),
        "draw":               ("draw_pct",               "draw"),
        "away_win":           ("away_win_pct",           "away_win"),
        "over_2_5":           ("over_2_5_pct",           "over_2_5"),
        "under_2_5":          ("under_2_5_pct",          "under_2_5"),
        "over_3_5":           ("over_3_5_pct",           "over_3_5"),
        "under_3_5":          ("under_3_5_pct",          "under_3_5"),
        "btts_yes":           ("btts_yes_pct",           "btts_yes"),
        "btts_no":            ("btts_no_pct",            "btts_no"),
        "over_9_5_corners":   ("over_9_5_corners_pct",  "over_9_5_corners"),
        "under_9_5_corners":  ("under_9_5_corners_pct", "under_9_5_corners"),
        "over_3_5_cards":     ("over_3_5_cards_pct",    "over_3_5_cards"),
        "under_3_5_cards":    ("under_3_5_cards_pct",   "under_3_5_cards"),
        "red_card":           ("red_card_pct",           "red_card"),
    }

    from collections import defaultdict as _dd

    # comp_code from stored field; fall back to name→code mapping for older records
    _NAME_TO_CODE = {
        "Serie A": "SA", "Serie B": "SB", "La Liga": "PD", "Premier League": "PL", "Champions League": "CL",
        "UEFA Europa League": "EL", "UEFA Conference League": "ECL",
        "UEFA Super Cup": "USC", "FIFA World Cup": "WC",
        "WCQ Europe": "WCQE", "WCQ Americas": "WCQA", "WCQ CONCACAF": "WCQC",
        "WCQ Asia": "WCQAS", "WCQ Africa": "WCQAF", "Brasileirao Serie A": "BSA",
    }

    def _comp_code(p: dict) -> str:
        return (p.get("competition_code")
                or _NAME_TO_CODE.get(p.get("competition", ""), "?"))

    # Two separate questions (18/11/2026 — they used to be mixed in one number):
    #   market : bookmaker implied % (real odds only) vs what happened -> "where the market is wrong"
    #   model  : the model's own % vs what happened, every settled match -> "is the model calibrated"
    accum: dict[str, list] = {k: [] for k in MARKET_MAP}
    accum_by_comp: dict[str, dict[str, list]] = _dd(lambda: {k: [] for k in MARKET_MAP})
    model_accum: dict[str, list] = {k: [] for k in MARKET_MAP}
    model_by_comp: dict[str, dict[str, list]] = _dd(lambda: {k: [] for k in MARKET_MAP})

    for p in resolved:
        outcomes = p.get("outcomes", {})
        consensus = p.get("live_odds", {}).get("consensus", {})
        code = _comp_code(p)

        for mkt_key, (pred_field, outcome_key) in MARKET_MAP.items():
            did_hit = outcomes.get(outcome_key)
            if did_hit is None:
                continue
            model_pct = p.get(pred_field)
            if model_pct:
                model_accum[mkt_key].append((model_pct, did_hit))
                model_by_comp[code][mkt_key].append((model_pct, did_hit))
            implied = _market_implied_pct(mkt_key, consensus)
            if implied is None:
                continue
            accum[mkt_key].append((implied, did_hit))
            accum_by_comp[code][mkt_key].append((implied, did_hit))

    def _mkt_stats(data_points: list) -> dict:
        n = len(data_points)
        if n == 0:
            return {"implied_pct": None, "actual_pct": None,
                    "edge": None, "sample_size": 0, "calibration_buckets": []}
        avg_implied = round(sum(x[0] for x in data_points) / n, 1)
        actual = round(sum(1 for _, hit in data_points if hit) / n * 100, 1)
        buckets: dict[int, list] = _dd(list)
        for imp, hit in data_points:
            lo = min(int(imp // 10) * 10, 90)
            buckets[lo].append((imp, hit))
        cal_buckets = []
        for lo in sorted(buckets):
            pts = buckets[lo]
            cal_buckets.append({
                "range":      f"{lo}-{lo+10}%",
                "pred_avg":   round(sum(x[0] for x in pts) / len(pts), 1),
                "actual_pct": round(sum(1 for _, h in pts if h) / len(pts) * 100, 1),
                "n":          len(pts),
            })
        hits = sum(1 for _, hit in data_points if hit)
        lo, hi = _wilson(hits, n)
        return {"implied_pct": avg_implied, "actual_pct": actual,
                "edge": round(actual - avg_implied, 1),
                "actual_low": lo, "actual_high": hi,
                # outside the Wilson interval of what happened = unlikely to be noise alone
                "significant": not (lo <= avg_implied <= hi),
                "sample_size": n, "calibration_buckets": cal_buckets}

    result = {}
    for mkt_key in MARKET_MAP:
        result[mkt_key] = _mkt_stats(accum[mkt_key])

    # Add per-competition breakdown
    by_comp: dict[str, dict] = {}
    for code, mkt_accum in accum_by_comp.items():
        by_comp[code] = {mkt: _mkt_stats(pts) for mkt, pts in mkt_accum.items()}
    result["_by_competition"] = by_comp

    # The model against reality (implied_pct here = the model's own average %)
    result["_model"] = {mkt: _mkt_stats(pts) for mkt, pts in model_accum.items()}
    result["_model_by_competition"] = {
        code: {mkt: _mkt_stats(pts) for mkt, pts in m.items()} for code, m in model_by_comp.items()
    }
    result["_meta"] = {
        "settled": len(resolved),
        "with_odds": sum(1 for p in resolved if (p.get("live_odds") or {}).get("consensus")),
        "odds_markets": sorted(_ODDS_KEY_MAP),
    }

    return jsonify(result)


def _shadow_report(preds: list[dict], n_boot: int = 2000, seed: int = 42) -> dict:
    """
    Compare production 1X2 with the shadow variants (predictor/shadow.py) on the
    settled matches predicted during the trial. Brier and log-loss, paired
    bootstrap interval on the Brier difference, average said vs happened.
    """
    import math as _m
    import random as _r
    from predictor import shadow as sh

    keys = ("home_win", "draw", "away_win")
    rows = []
    for p in preds:
        s = p.get("shadow") or {}
        o = p.get("outcomes") or {}
        if not s.get("variants") or not o or (p.get("created_at") or "") < sh.TRIAL_START:
            continue
        if not all(o.get(k) is not None for k in keys):
            continue
        rows.append((p, [1.0 if o.get(k) else 0.0 for k in keys]))

    def brier(v, y):
        return sum((v[i] / 100 - y[i]) ** 2 for i in range(3))

    def logloss(v, y):
        i = y.index(1.0) if 1.0 in y else 0
        return -_m.log(max(v[i] / 100, 1e-4))

    prod = [[p.get("home_win_pct") or 0, p.get("draw_pct") or 0, p.get("away_win_pct") or 0] for p, _ in rows]
    ys = [y for _, y in rows]
    n = len(rows)
    real = [round(100 * sum(y[i] for y in ys) / n, 1) for i in range(3)] if n else None

    def summary(vs):
        return {
            "brier": round(sum(brier(v, y) for v, y in zip(vs, ys)) / n, 4),
            "logloss": round(sum(logloss(v, y) for v, y in zip(vs, ys)) / n, 4),
            "avg_said": [round(sum(v[i] for v in vs) / n, 1) for i in range(3)],
        }

    out = {"trial_start": sh.TRIAL_START, "trial_end": sh.TRIAL_END, "settled": n,
           "min_settled": sh.MIN_SETTLED, "min_gain": sh.MIN_GAIN,
           "happened": real, "production": summary(prod) if n else None, "variants": {}}
    if not n:
        return out
    rng = _r.Random(seed)
    for name in ("fix", "fix_cal", "fix_form45"):
        vs, idx = [], []
        for j, (p, _) in enumerate(rows):
            v = ((p["shadow"]["variants"].get(name) or {}).get("blend"))
            if v:
                vs.append(v); idx.append(j)
        if not vs:
            continue
        diffs = [brier(prod[j], ys[j]) - brier(v, ys[j]) for v, j in zip(vs, idx)]  # > 0 = variant better
        m = len(diffs)
        boots = sorted(sum(diffs[rng.randrange(m)] for _ in range(m)) / m for _ in range(n_boot))
        lo, hi = boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]
        gain = sum(diffs) / m
        sub_ys = [ys[j] for j in idx]
        summ = {
            "n": m,
            "brier": round(sum(brier(v, y) for v, y in zip(vs, sub_ys)) / m, 4),
            "logloss": round(sum(logloss(v, y) for v, y in zip(vs, sub_ys)) / m, 4),
            "avg_said": [round(sum(v[i] for v in vs) / m, 1) for i in range(3)],
            "gain_vs_production": round(gain, 4), "gain_low": round(lo, 4), "gain_high": round(hi, 4),
        }
        summ["passes"] = bool(m >= sh.MIN_SETTLED and gain >= sh.MIN_GAIN and lo > 0)
        out["variants"][name] = summ
    return out


@app.route("/api/shadow-report")
def shadow_report():
    """Shadow trial 18/11 -> 23/12/2026: production vs candidate fixes (read-only)."""
    return jsonify(_shadow_report(_load_resolved_preds_full()))


def _llm_usage_report(preds: list[dict], days: int = 7, now=None, daily_budget=None) -> dict:
    """
    LLM calls and tokens per UTC day, summed from the `llm_usage` stored with each prediction.
    Monitoring only. Lower bound: counts this app's stored predictions (a re-run replaces the
    earlier record) and not other uses of the same Groq key; the Groq console is the authority.
    """
    now = now or datetime.now(timezone.utc)
    first_day = (now - timedelta(days=days - 1)).date().isoformat()
    today = now.date().isoformat()

    def blank():
        return {"predictions": 0, "with_usage": 0, "calls": 0, "prompt_tokens": 0,
                "completion_tokens": 0, "total_tokens": 0, "rate_limited": 0, "errors": 0, "by_model": {}}

    by_day: dict[str, dict] = {}
    for p in preds:
        day = (p.get("created_at") or "")[:10]
        if not day or day < first_day:
            continue
        row = by_day.setdefault(day, blank())
        row["predictions"] += 1
        u = p.get("llm_usage") or {}
        if not u:
            continue
        row["with_usage"] += 1
        for k in ("calls", "prompt_tokens", "completion_tokens", "total_tokens", "rate_limited", "errors"):
            row[k] += int(u.get(k) or 0)
        for model, m in (u.get("by_model") or {}).items():
            agg = row["by_model"].setdefault(model, {"calls": 0, "total_tokens": 0})
            agg["calls"] += int(m.get("calls") or 0)
            agg["total_tokens"] += int(m.get("total_tokens") or 0)

    today_row = by_day.get(today) or blank()
    pct = round(100.0 * today_row["total_tokens"] / daily_budget, 1) if daily_budget else None
    return {
        "today": {"day": today, **today_row},
        "today_pct_of_daily_budget": pct,
        "daily_budget_tokens": daily_budget,
        "days": [{"day": d, **by_day[d]} for d in sorted(by_day, reverse=True)],
        "note": "Lower bound: only this app's stored predictions; the Groq console is the authority. "
                "Set LLM_DAILY_TOKEN_BUDGET (from the Groq Limits page) to get the percentage.",
    }


@app.route("/api/llm-usage")
def llm_usage():
    """LLM calls/tokens per day (read-only, no secrets). Watched by Fedor."""
    try:
        days = max(1, min(int(request.args.get("days", 7)), 30))
    except ValueError:
        days = 7
    try:
        budget = int(os.getenv("LLM_DAILY_TOKEN_BUDGET", "0") or 0) or None
    except ValueError:
        budget = None
    data = _cache.get_or_fetch(
        f"llm-usage:{days}:{budget}",
        lambda: _llm_usage_report(_load_preds(1000), days, daily_budget=budget),
        10,
    )
    return jsonify(data)


@app.route("/api/ledger")
def ledger():
    """
    The cash book: flat 1-unit stake on every value bet (model beat the odds
    stored at prediction time by >= min_edge points), settled on real results.
    ?min_edge=3 (default MIN_EDGE_PCT).
    """
    try:
        min_edge = float(request.args.get("min_edge", MIN_EDGE_PCT))
    except (TypeError, ValueError):
        min_edge = MIN_EDGE_PCT
    return jsonify(_simulate_ledger(_load_resolved_preds_full(), min_edge=min_edge))


@app.route("/api/odds/closing-snapshot", methods=["POST"])
@require_admin
def closing_snapshot():
    """
    Store a late ("closing") price for value-bet predictions kicking off within
    ?hours=6, so the ledger can measure closing-line value (CLV). Uses only the
    batch h2h/totals request per competition (cached 60 min, no per-event BTTS
    call) and is skipped when the Odds API quota is low.
    """
    from data import odds_quota as _oq
    if not os.getenv("ODDS_API_KEY"):
        return jsonify({"skipped": "no ODDS_API_KEY"}), 200
    if _oq.is_low() or _oq.is_blocked():
        return jsonify({"skipped": "odds quota low", "quota": _oq.summary()}), 200
    try:
        hours = max(1.0, min(24.0, float(request.args.get("hours", 6))))
    except (TypeError, ValueError):
        hours = 6.0

    now = datetime.now(timezone.utc)
    targets = []
    for p in _load_unresolved_preds():
        ko = _kickoff_of(p)
        consensus = (p.get("live_odds") or {}).get("consensus") or {}
        if not ko or not consensus or not (now <= ko <= now + timedelta(hours=hours)):
            continue
        has_value = False
        for mkt_key, pred_field in _VALUE_MARKETS.items():
            implied = _market_implied_pct(mkt_key, consensus)
            if implied is not None and (p.get(pred_field) or 0) - implied >= MIN_EDGE_PCT:
                has_value = True
                break
        if has_value:
            targets.append(p)

    client = get_odds()
    stored, missed = [], []
    for p in targets:
        code = p.get("competition_code")
        home, _, away = (p.get("match_label") or "").partition(" vs ")
        sport = SPORT_KEYS.get(code) if code else None
        if not sport or not home or not away:
            missed.append({"fixture_id": p["fixture_id"], "reason": "no sport key / teams"})
            continue
        batch = client._get_odds(sport, markets=["h2h", "totals"])
        if isinstance(batch, dict):
            missed.append({"fixture_id": p["fixture_id"], "reason": batch.get("error", "odds error")})
            continue
        event = client._find_event(batch, home, away)
        if not event:
            missed.append({"fixture_id": p["fixture_id"], "reason": "event not listed"})
            continue
        parsed = client._parse_event(event)
        _update_pred_data(p["fixture_id"], {
            "closing_odds": {"consensus": parsed.get("consensus", {})},
            "closing_fetched_at": now.isoformat(),
        })
        stored.append({"fixture_id": p["fixture_id"], "match_label": p.get("match_label")})

    return jsonify({"hours": hours, "candidates": len(targets), "stored": stored,
                    "missed": missed, "quota_remaining": client.quota_remaining})


@app.route("/api/prediction-history")
def prediction_history():
    """
    Returns resolved predictions with predicted vs actual outcomes for the history view.
    Each entry includes match info, the model's top predicted result, the actual result,
    and whether the prediction was correct.
    """
    resolved = _load_resolved_preds_full()

    _NAME_TO_CODE = {
        "Serie A": "SA", "Serie B": "SB", "La Liga": "PD", "Premier League": "PL", "Champions League": "CL",
        "UEFA Europa League": "EL", "UEFA Conference League": "ECL",
        "UEFA Super Cup": "USC", "FIFA World Cup": "WC",
        "WCQ Europe": "WCQE", "WCQ Americas": "WCQA", "WCQ CONCACAF": "WCQC",
        "WCQ Asia": "WCQAS", "WCQ Africa": "WCQAF", "Brasileirao Serie A": "BSA",
    }

    out = []
    for p in resolved:
        outcomes = p.get("outcomes", {})
        score = p.get("actual_score", {})

        hw = p.get("home_win_pct", 0) or 0
        dr = p.get("draw_pct", 0) or 0
        aw = p.get("away_win_pct", 0) or 0

        if hw >= dr and hw >= aw:
            predicted = "home_win"
        elif dr >= hw and dr >= aw:
            predicted = "draw"
        else:
            predicted = "away_win"

        if outcomes.get("home_win"):
            actual = "home_win"
        elif outcomes.get("draw"):
            actual = "draw"
        else:
            actual = "away_win"

        comp = p.get("competition", "")
        comp_code = p.get("competition_code") or _NAME_TO_CODE.get(comp, "?")

        out.append({
            "fixture_id":        p["fixture_id"],
            "match_label":       p.get("match_label", ""),
            "competition":       comp,
            "competition_code":  comp_code,
            "created_at":        p.get("created_at", ""),
            "result_fetched_at": p.get("result_fetched_at", ""),
            "actual_score":      score,
            "home_win_pct":      hw,
            "draw_pct":          dr,
            "away_win_pct":      aw,
            "over_2_5_pct":          p.get("over_2_5_pct", 0) or 0,
            "over_3_5_pct":          p.get("over_3_5_pct", 0) or 0,
            "btts_yes_pct":          p.get("btts_yes_pct", 0) or 0,
            "over_9_5_corners_pct":  p.get("over_9_5_corners_pct", 0) or 0,
            "over_3_5_cards_pct":    p.get("over_3_5_cards_pct", 0) or 0,
            "predicted_result":      predicted,
            "actual_result":     actual,
            "result_correct":    predicted == actual,
            "outcomes":          outcomes,
        })

    return jsonify(out)


@app.route("/api/model-calibration")
def model_calibration():
    """
    Per-market calibration curves for three prediction sources:
      - blend:   main fields (LLM+Poisson blend; pure Poisson for historical records)
      - llm:     llm_* fields (only predictions run with USE_LLM=true)
      - poisson: poisson_* fields, falling back to main fields for historical records
                 where llm_* are all zero (i.e. pre-blend era, Poisson-only)

    X-axis: model's own predicted probability (not bookmaker's implied odds).
    Y-axis: empirical hit rate within each 10% probability bucket.
    Also returns Brier score per source (lower = better, 0 = perfect).

    `?since=YYYY-MM-DD` restricts the sample to predictions CREATED on or
    after that date — used to evaluate the LLM-blend experiment window.
    """
    since = (request.args.get("since") or "").strip()
    if since:
        try:
            since_dt = datetime.fromisoformat(since)
            if since_dt.tzinfo is None:
                since_dt = since_dt.replace(tzinfo=timezone.utc)
        except ValueError:
            return jsonify({"error": "since must be an ISO date, e.g. 2026-09-28"}), 400

        def _created(p: dict) -> datetime | None:
            try:
                dt = datetime.fromisoformat(str(p.get("created_at", "")))
                return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
            except ValueError:
                return None
        resolved = [p for p in _load_resolved_preds_full()
                    if (_created(p) or datetime.min.replace(tzinfo=timezone.utc)) >= since_dt]
    else:
        resolved = _load_resolved_preds()

    MARKETS = {
        "home_win": ("home_win_pct",  "llm_home_win_pct", "poisson_home_win_pct", "home_win"),
        "draw":     ("draw_pct",      "llm_draw_pct",     "poisson_draw_pct",     "draw"),
        "away_win": ("away_win_pct",  "llm_away_win_pct", "poisson_away_win_pct", "away_win"),
        "over_2_5": ("over_2_5_pct", "llm_over_2_5_pct", "poisson_over_2_5_pct", "over_2_5"),
        "btts_yes": ("btts_yes_pct", "llm_btts_yes_pct", "poisson_btts_yes_pct", "btts_yes"),
    }

    def _stats(pts: list) -> dict | None:
        if not pts:
            return None
        n = len(pts)
        brier = round(sum((p / 100 - (1 if h else 0)) ** 2 for p, h in pts) / n, 4)
        from collections import defaultdict
        buckets: dict[int, list] = defaultdict(list)
        for p, h in pts:
            lo = min(int(p // 10) * 10, 90)
            buckets[lo].append((p, h))
        cal = []
        for lo in sorted(buckets):
            bp = buckets[lo]
            cal.append({
                "range":      f"{lo}-{lo+10}%",
                "pred_avg":   round(sum(x[0] for x in bp) / len(bp), 1),
                "actual_pct": round(sum(1 for _, h in bp if h) / len(bp) * 100, 1),
                "n":          len(bp),
            })
        return {"calibration_buckets": cal, "brier_score": brier, "sample_size": n}

    from collections import defaultdict as _dd2

    _NAME_TO_CODE2 = {
        "Serie A": "SA", "Serie B": "SB", "La Liga": "PD", "Premier League": "PL", "Champions League": "CL",
        "UEFA Conference League": "ECL", "FIFA World Cup": "WC",
        "WCQ Europe": "WCQE", "WCQ Americas": "WCQA", "WCQ CONCACAF": "WCQC",
        "WCQ Asia": "WCQAS", "WCQ Africa": "WCQAF", "Brasileirao Serie A": "BSA",
    }

    def _pcomp(p: dict) -> str:
        return (p.get("competition_code")
                or _NAME_TO_CODE2.get(p.get("competition", ""), "?"))

    # per-market overall + per-competition accumulators
    # structure: {mkt: {src: [pts]}}  and  {comp: {mkt: {src: [pts]}}}
    overall: dict[str, dict[str, list]] = {
        mkt: {"blend": [], "llm": [], "poisson": []} for mkt in MARKETS
    }
    by_comp: dict[str, dict[str, dict[str, list]]] = _dd2(
        lambda: {mkt: {"blend": [], "llm": [], "poisson": []} for mkt in MARKETS}
    )

    for p in resolved:
        code = _pcomp(p)
        for mkt_key, (blend_f, llm_f, poi_f, out_key) in MARKETS.items():
            did_hit = p.get("outcomes", {}).get(out_key)
            if did_hit is None:
                continue
            blend_pct   = p.get(blend_f, 0.0) or 0.0
            llm_pct     = p.get(llm_f,   0.0) or 0.0
            poisson_pct = p.get(poi_f,   0.0) or 0.0

            for store in (overall[mkt_key], by_comp[code][mkt_key]):
                if blend_pct > 0:
                    store["blend"].append((blend_pct, did_hit))
                if llm_pct > 0:
                    store["llm"].append((llm_pct, did_hit))
                if poisson_pct > 0:
                    store["poisson"].append((poisson_pct, did_hit))
                elif llm_pct == 0 and blend_pct > 0:
                    store["poisson"].append((blend_pct, did_hit))

    result = {}
    for mkt_key in MARKETS:
        result[mkt_key] = {src: _stats(pts) for src, pts in overall[mkt_key].items()}

    result["_by_competition"] = {
        code: {
            mkt: {src: _stats(pts) for src, pts in srcs.items()}
            for mkt, srcs in mkts.items()
        }
        for code, mkts in by_comp.items()
    }
    result["_since"] = since or None
    result["_sample_size"] = len(resolved)

    return jsonify(result)


def _delete_unplayed_preds() -> int:
    """Delete all predictions that have no recorded actual score (unplayed matches).
    Returns the number of rows deleted.
    """
    if _USE_PG:
        with _get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM predictions "
                    "WHERE data::jsonb ->> 'actual_score' IS NULL "
                    "AND (data::jsonb -> 'outcomes') IS NULL"
                )
                return cur.rowcount
    else:
        with _get_conn() as conn:
            cur = conn.execute(
                "DELETE FROM predictions "
                "WHERE json_extract(data, '$.actual_score') IS NULL "
                "AND json_extract(data, '$.outcomes') IS NULL"
            )
            return cur.rowcount


@app.route("/api/predictions/unplayed", methods=["DELETE"])
@require_admin
def delete_unplayed_predictions():
    """Delete stored predictions for matches that have not yet been played.
    Unplayed = no actual_score and no outcomes recorded.
    After calling this, predictions will be re-generated fresh on the next
    POST /api/predict request for each fixture.
    """
    try:
        deleted = _delete_unplayed_preds()
        return jsonify({"deleted": deleted})
    except Exception as e:
        logger.exception("delete unplayed predictions error")
        return jsonify({"error": str(e)}), 500


@app.route("/api/cache/clear", methods=["POST"])
@require_admin
def clear_cache():
    """Force-refresh all cached data."""
    body = request.get_json(force=True, silent=True) or {}
    prefix = body.get("prefix", "")
    if prefix:
        count = _cache.invalidate_prefix(prefix)
    else:
        count = _cache.clear_expired()
    return jsonify({"deleted": count})


# ── Serve Vue.js frontend (production) ────────────────────────────────────────────────

@app.route("/", defaults={"path": ""})
@app.route("/<path:path>")
def serve_frontend(path: str):
    """Serve the static frontend for all non-API routes."""
    static = Path("frontend_static")
    if path and (static / path).exists():
        return send_from_directory("frontend_static", path)
    return send_from_directory("frontend_static", "index.html")


# ── Entry point ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    _init_pred_db()
    port = int(os.getenv("PORT", "5050"))
    debug = os.getenv("FLASK_ENV", "production") == "development"
    logger.info("Betting API server starting on port %d", port)
    app.run(host="0.0.0.0", port=port, debug=debug)
