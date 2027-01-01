"""
Walk-forward test of the statistical model on a league season.

Every match of `current` is predicted with only what was known before kick-off,
through the same functions production uses (shrinkage, form weighting, Poisson
with H2H, confidence). League constants come from `previous` only, so the model
never sees the matches it is judged on. The LLM panel cannot be replayed and is
NOT part of this test.

Data: free CSVs from https://www.football-data.co.uk (E0 = Premier League).
Usage: python scripts/backtest_league.py PREVIOUS.csv CURRENT.csv PL [--cross-season]
"""
from __future__ import annotations

import csv
import math
import random
import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from football.models import HeadToHead, TeamForm, TeamStats  # noqa: E402
from predictor import poisson as P  # noqa: E402
from predictor import shrinkage as S  # noqa: E402
from predictor.orchestrator import BettingOrchestrator as O  # noqa: E402
from predictor.xg_proxy import xg_from_shots  # noqa: E402

MIN_EDGE = 3.0  # same threshold as api_server.MIN_EDGE_PCT


def load(path):
    rows = [r for r in csv.DictReader(open(path, encoding="utf-8-sig")) if r.get("FTHG")]
    for r in rows:
        r["date"] = datetime.strptime(r["Date"], "%d/%m/%Y")
    return sorted(rows, key=lambda r: r["date"])


def set_constants(prev, code):
    n = len(prev)
    mean = lambda k: sum(float(r[k]) for r in prev) / n
    home, away = mean("FTHG"), mean("FTAG")
    goals = (home + away) / 2
    P.LEAGUE_AVG_XG[code] = goals * goals / away
    P.HOME_ADVANTAGE[code] = home / away
    P.LEAGUE_AVG_CORNERS[code] = mean("HC") + mean("AC")
    P.LEAGUE_AVG_CARDS[code] = {"yellow": mean("HY") + mean("AY"), "red": mean("HR") + mean("AR")}
    xg = xg_from_shots((mean("HST") + mean("AST")) / 2)
    S.LEAGUE_AVERAGES[code] = {
        "goals_scored_pg": goals, "goals_conceded_pg": goals, "xg_pg": xg, "xga_pg": xg,
        "corners_pg": (mean("HC") + mean("AC")) / 2, "yellow_cards_pg": (mean("HY") + mean("AY")) / 2,
        "red_cards_pg": (mean("HR") + mean("AR")) / 2,
    }


def side(r, team):
    home = r["HomeTeam"] == team
    a, b = ("H", "A") if home else ("A", "H")
    return {"scored": int(r[f"FT{a}G"]), "conceded": int(r[f"FT{b}G"]),
            "sot": float(r[f"{a}ST"]), "sot_against": float(r[f"{b}ST"]),
            "corners": float(r[f"{a}C"]), "yellow": float(r[f"{a}Y"]), "red": float(r[f"{a}R"])}


def team_inputs(team, before, form_pool, stats_pool, code):
    played = [r for r in form_pool if r["date"] < before and team in (r["HomeTeam"], r["AwayTeam"])][-10:]
    games = [side(r, team) for r in played]
    form = TeamForm(
        team_name=team,
        results=["W" if g["scored"] > g["conceded"] else "D" if g["scored"] == g["conceded"] else "L" for g in games],
        goals_scored=[g["scored"] for g in games], goals_conceded=[g["conceded"] for g in games],
        home_record="", away_record="")
    st = TeamStats(team_name=team, competition=code)
    avg = lambda xs: round(sum(xs) / len(xs), 2) if xs else 0.0
    if games:
        st.goals_scored_pg = avg(form.goals_scored)
        st.goals_conceded_pg = avg(form.goals_conceded)
        st.games_played = len(games)
    # ESPN summaries in production: last 60 days
    recent = [side(r, team) for r in stats_pool
              if before - timedelta(days=60) <= r["date"] < before and team in (r["HomeTeam"], r["AwayTeam"])]
    if recent:
        st.xg_pg = xg_from_shots(avg([g["sot"] for g in recent]))
        st.xga_pg = xg_from_shots(avg([g["sot_against"] for g in recent]))
        st.corners_pg = avg([g["corners"] for g in recent])
        st.yellow_cards_pg = avg([g["yellow"] for g in recent])
        st.red_cards_pg = avg([g["red"] for g in recent])
        if st.games_played == 0:
            st.games_played = len(recent)
    return st, form


def h2h_before(home, away, before, pool):
    last = [r for r in pool if r["date"] < before and {r["HomeTeam"], r["AwayTeam"]} == {home, away}][-5:]
    if not last:
        return None
    hw = sum(1 for r in last if (r["FTR"] == "H" and r["HomeTeam"] == home) or (r["FTR"] == "A" and r["AwayTeam"] == home))
    d = sum(1 for r in last if r["FTR"] == "D")
    return HeadToHead(home_team=home, away_team=away, total_meetings=len(last),
                      home_wins=hw, draws=d, away_wins=len(last) - hw - d)


def predict(prev, cur, code, cross_season=False):
    history = prev + cur
    out = []
    for m in cur:
        home, away, day = m["HomeTeam"], m["AwayTeam"], m["date"]
        pool = history if cross_season else cur
        hs, hf = team_inputs(home, day, pool, history, code)
        as_, af = team_inputs(away, day, pool, history, code)
        for st, form in ((hs, hf), (as_, af)):
            S.apply_shrinkage(st, code)
            O._apply_form_weighting(st, form)
        h2h = h2h_before(home, away, day, history)
        res = P.compute_poisson(hs, as_, code, head_to_head=h2h)
        corners = P.compute_corner_poisson(hs.corners_pg, as_.corners_pg, code)
        cards = P.compute_cards_poisson(hs.yellow_cards_pg, as_.yellow_cards_pg,
                                        hs.red_cards_pg, as_.red_cards_pg, code)
        out.append({
            "m": m, "conf": O._poisson_confidence(res, hs, as_, h2h),
            "x12": (res.home_win_pct / 100, res.draw_pct / 100, res.away_win_pct / 100),
            "over": res.over_2_5_pct / 100, "btts": res.btts_yes_pct / 100,
            "corners": corners.over_9_5_corners_pct / 100, "cards": cards.over_3_5_yellow_pct / 100,
        })
    return out


# ── scoring ─────────────────────────────────────────────────────────────────

IDX = {"H": 0, "D": 1, "A": 2}


def brier3(p, i):
    return sum((p[k] - (1 if k == i else 0)) ** 2 for k in range(3))


def boot(values, n=5000):
    rng = random.Random(1)
    means = sorted(sum(rng.choice(values) for _ in values) / len(values) for _ in range(n))
    return means[int(n * .025)], means[int(n * .975)]


def odds(r, *cols):
    try:
        v = [float(r[c]) for c in cols]
    except (KeyError, ValueError):
        return None
    return v if all(x > 1 for x in v) else None


def report(preds, prev, label):
    n = len(preds)
    freq = [sum(r["FTR"] == k for r in prev) / len(prev) for k in "HDA"]
    idx = [IDX[x["m"]["FTR"]] for x in preds]
    print(f"\n=== {label}: {n} partite, {preds[0]['m']['Date']} - {preds[-1]['m']['Date']} ===")

    market = []
    for x in preds:
        o = odds(x["m"], "AvgCH", "AvgCD", "AvgCA")
        s = sum(1 / v for v in o) if o else None
        market.append([1 / v / s for v in o] if o else None)

    rows = {"modello": [x["x12"] for x in preds], "frequenze 2025/26": [freq] * n,
            "mercato (chiusura)": market}
    print("1X2                  Brier   logloss  pronostico giusto")
    for name, probs in rows.items():
        pairs = [(p, i) for p, i in zip(probs, idx) if p]
        b = sum(brier3(p, i) for p, i in pairs) / len(pairs)
        ll = -sum(math.log(max(p[i], 1e-6)) for p, i in pairs) / len(pairs)
        hit = sum(max(range(3), key=lambda k: p[k]) == i for p, i in pairs) / len(pairs)
        print(f"{name:20s} {b:.4f}  {ll:.4f}   {hit:.1%}  (n={len(pairs)})")
    for other in ("frequenze 2025/26", "mercato (chiusura)"):
        diff = [brier3(p, i) - brier3(q, i) for p, q, i in zip(rows["modello"], rows[other], idx) if q]
        lo, hi = boot(diff)
        print(f"  Brier modello - {other}: {sum(diff)/len(diff):+.4f}  IC95 [{lo:+.4f}, {hi:+.4f}]  (negativo = meglio il modello)")

    print("\nProbabilità media del modello contro frequenza reale")
    for k, name in enumerate(("casa", "pari", "trasferta")):
        print(f"  {name:10s} modello {sum(x['x12'][k] for x in preds)/n:.1%}  reale {sum(i == k for i in idx)/n:.1%}")

    actual = {
        "over 2.5": ("over", lambda r: int(r["FTHG"]) + int(r["FTAG"]) > 2),
        "BTTS": ("btts", lambda r: int(r["FTHG"]) > 0 and int(r["FTAG"]) > 0),
        "corner >9.5": ("corners", lambda r: int(r["HC"]) + int(r["AC"]) > 9),
        "gialli >3.5": ("cards", lambda r: int(r["HY"]) + int(r["AY"]) > 3),
    }
    print("\nMercato       modello  reale   Brier   Brier base 2025/26  pronostico giusto")
    for name, (key, fn) in actual.items():
        y = [fn(x["m"]) for x in preds]
        p = [x[key] for x in preds]
        base = sum(fn(r) for r in prev) / len(prev)
        print(f"{name:12s}  {sum(p)/n:.1%}   {sum(y)/n:.1%}  {sum((a-b)**2 for a,b in zip(p,y))/n:.4f}  "
              f"{sum((base-b)**2 for b in y)/n:.4f}              {sum((a>.5)==b for a,b in zip(p,y))/n:.1%}")

    # value bets, same rule as production: edge >= MIN_EDGE on the price, confidence not low
    bets = []
    for x in preds:
        r, mine = x["m"], []
        if x["conf"] == "low":
            continue
        o = odds(r, "B365H", "B365D", "B365A")
        if o:
            for k, name in enumerate(("casa", "pari", "trasferta")):
                mine.append((name, x["x12"][k], o[k], IDX[r["FTR"]] == k))
        t = odds(r, "B365>2.5", "B365<2.5")
        if t:
            over = int(r["FTHG"]) + int(r["FTAG"]) > 2
            mine.append(("over 2.5", x["over"], t[0], over))
            mine.append(("under 2.5", 1 - x["over"], t[1], not over))
        good = [(name, (p - 1 / o_) * 100, o_, won, r["Date"]) for name, p, o_, won in mine if (p - 1 / o_) * 100 >= MIN_EDGE]
        bets.extend(good)
    print(f"\nScommesse con valore (edge >= {MIN_EDGE:g} punti, quote Bet365 pre-partita, 1 unità fissa)")
    groups = {"tutte": bets}
    for name in ("casa", "pari", "trasferta", "over 2.5", "under 2.5"):
        groups[name] = [b for b in bets if b[0] == name]
    for name, g in groups.items():
        if not g:
            continue
        pnl = [b[2] - 1 if b[3] else -1 for b in g]
        lo, hi = boot(pnl)
        print(f"  {name:10s} n={len(g):3d}  vinte {sum(b[3] for b in g)/len(g):.0%}  profitto {sum(pnl):+7.1f}  "
              f"ROI {sum(pnl)/len(g):+.1%}  IC95 [{lo:+.0%}, {hi:+.0%}]")
    conf = {}
    for x, i in zip(preds, idx):
        c = conf.setdefault(x["conf"], [0, 0])
        c[0] += 1
        c[1] += max(range(3), key=lambda k: x["x12"][k]) == i
    print("\nPer affidabilità: " + ", ".join(f"{k}: {h}/{t} = {h/t:.0%}" for k, (t, h) in conf.items()))


def main():
    prev, cur, code = load(sys.argv[1]), load(sys.argv[2]), sys.argv[3]
    cross = "--cross-season" in sys.argv
    set_constants(prev, code)
    preds = predict(prev, cur, code, cross)
    mode = "forma anche dalla stagione scorsa" if cross else "forma solo di questa stagione"
    report(preds, prev, f"{code}, {mode}")
    if len(preds) > 100:
        report(preds[50:], prev, f"{code}, {mode}, senza le prime 50 partite")


if __name__ == "__main__":
    main()
