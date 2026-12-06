"""
Opening and closing moneylines from ESPN's public API (no key): scoreboard per date for event ids, then the core odds
endpoint per event, which lists each sportsbook's open and current/close lines. ESPN has open lines from 2023-24 on
(Caesars / Betfair, ESPN BET in 2024-25, DraftKings from 2025-26); 2021-23 carry one line only. Polite: one request
at a time, resumable. Output: data/raw/espn_odds/<date>.json (list of events with all provider entries, raw).
Usage: python -m research.espn_odds_fetch [first_date last_date]  (YYYYMMDD, default the 2023-24 season to yesterday)
"""
import json
import sys
import time
import urllib.request
from datetime import date, timedelta

from research.config import PROCESSED_DIR, RAW_DIR

OUT = RAW_DIR / "espn_odds"
SB = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={}"
OD = "https://sports.core.api.espn.com/v2/sports/basketball/leagues/nba/events/{0}/competitions/{0}/odds"


def get(url):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-script"}), timeout=30) as r:
                return json.loads(r.read())
        except Exception as e:
            print("retry", url[-40:], e, flush=True)
            time.sleep(10 * (attempt + 1))
    return None


def side(o):
    """open / close / current each hold moneyLine, spread and pointSpread sub-objects (fixed 6 Dec: the first version
    read the moneyline one level too high and stored None)."""
    def ml(x):
        m = (x or {}).get("moneyLine") or {}
        return m.get("american") or m.get("alternateDisplayValue")
    def ps(x):
        m = (x or {}).get("pointSpread") or {}
        return m.get("value")
    return {"ml": o.get("moneyLine"), "open": ml(o.get("open")), "close": ml(o.get("close")), "current": ml(o.get("current")),
            "open_spread": ps(o.get("open")), "close_spread": ps(o.get("close"))}


def main():
    import pandas as pd
    OUT.mkdir(exist_ok=True)
    if len(sys.argv) == 3:
        d0, d1 = (date(int(a[:4]), int(a[4:6]), int(a[6:])) for a in sys.argv[1:])
        dates = [d0 + timedelta(i) for i in range((d1 - d0).days + 1)]
    else:
        g = pd.read_csv(PROCESSED_DIR / "dl_games.csv")
        dates = sorted({date.fromisoformat(x) for x in g.date[g.season >= "2023-24"]})
    for d in dates:
        f = OUT / f"{d:%Y%m%d}.json"
        if f.exists():
            continue
        sb = get(SB.format(f"{d:%Y%m%d}"))
        if sb is None:
            continue
        events = []
        for e in sb.get("events", []):
            c = e["competitions"][0]
            teams = {t["homeAway"]: t["team"]["abbreviation"] for t in c["competitors"]}
            od = get(OD.format(e["id"])) or {}
            books = []
            for it in od.get("items", []):
                books.append({"provider": it.get("provider", {}).get("name"), "spread": it.get("spread"), "total": it.get("overUnder"),
                              "home": side(it.get("homeTeamOdds", {})), "away": side(it.get("awayTeamOdds", {}))})
            events.append({"id": e["id"], "date": e["date"], "home": teams.get("home"), "away": teams.get("away"), "books": books})
            time.sleep(0.7)
        f.write_text(json.dumps(events))
        print(d, len(events), flush=True)


if __name__ == "__main__":
    main()
