"""
The daily job: predict today's NBA games with both models, record results, refresh the Finnish leagues, publish the
portfolio's data.

Runs every 15 minutes (Task Scheduler). Each run:
1. Records the results of yesterday's and today's finished games (ESPN scoreboard).
2. For games tipping off within the next LEAD_MIN minutes that have no prediction yet: fetches ESPN's injury list now,
   predicts with the PyTorch player model (players listed Out removed from the roster), asks the deployed logistic
   regression on Fly.io for the same games, and takes one odds call. With a 15-minute cadence every game is predicted
   once, 60 to 75 minutes before tip-off. A game whose window was missed (PC asleep) is still predicted if it has not
   started.
3. With --finland (a separate task, twice a day): rebuilds the Finnish ratings and logs every upcoming Finnish game's
   prediction the first time it is seen.
4. Writes nba-season.json (and finland.json) and pushes them to the `data` branch, which the portfolio reads, only
   when something changed.

Everything is appended to data/live/ (git-ignored). Keys are read from .env and never printed.

Run: python -m research.daily_job [--finland] [--no-publish]
"""

import json
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytz
import requests
from dotenv import dotenv_values

from research.config import ROOT
from research.live_model import ESPN_TO_NBA, espn_out, predict, season_of

ET = pytz.timezone("America/New_York")
LIVE = ROOT / "data" / "live"
SCOREBOARD = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"
FLY = "https://predicting-nba.fly.dev/predict"
ODDS = "https://api.the-odds-api.com/v4/sports/basketball_nba/odds"
DASHBOARD = ROOT.parent / "visuals" / "nba-dashboard"          # the Finland pipeline lives there
DATA_WORKTREE = ROOT.parent / "pnba-data"                      # checkout of the `data` branch
LEAD_MIN = 75                                                  # predict a game when its tip-off is this close


def log(msg):
    print(f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S}Z  {msg}", flush=True)


def read_jsonl(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()] if path.exists() else []


def append_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def scoreboard(day):
    data = requests.get(SCOREBOARD, params={"dates": day.strftime("%Y%m%d")}, timeout=30).json()
    games = []
    for ev in data.get("events", []):
        comp = ev["competitions"][0]
        side = {c["homeAway"]: c for c in comp["competitors"]}
        abbr = lambda c: ESPN_TO_NBA.get(c["team"]["abbreviation"], c["team"]["abbreviation"])
        games.append({
            "id": ev["id"], "tip": ev["date"], "state": ev["status"]["type"]["state"],
            "season_type": ev.get("season", {}).get("type"),
            "home": abbr(side["home"]), "away": abbr(side["away"]),
            "home_name": side["home"]["team"]["displayName"], "away_name": side["away"]["team"]["displayName"],
            "home_pts": int(side["home"].get("score") or 0), "away_pts": int(side["away"].get("score") or 0),
        })
    return games


def shadow_probability(home, away):
    """The deployed regression's P(home win), from the same endpoint the portfolio's predictor uses."""
    for attempt in range(3):
        try:
            r = requests.get(FLY, params={"team1": home, "team2": away}, timeout=90)
            if r.status_code == 429:
                time.sleep(30)
                continue
            d = r.json()
            c = float(d["confidence"]) / 100
            return round(c if d["winner"] == home else 1 - c, 4)
        except Exception as e:
            log(f"shadow {home}-{away} failed ({type(e).__name__}), attempt {attempt + 1}")
            time.sleep(15)
    return None


def odds_now():
    """One call for all games: {(home_name, away_name): (home_price, away_price)} from Pinnacle."""
    key = dotenv_values(ROOT / ".env").get("ODDS_API_KEY")
    if not key:
        return {}, None
    r = requests.get(ODDS, params={"apiKey": key, "regions": "eu", "markets": "h2h", "oddsFormat": "decimal",
                                   "bookmakers": "pinnacle"}, timeout=30)
    if r.status_code != 200:
        log(f"odds status {r.status_code}")
        return {}, r.headers.get("x-requests-remaining")
    out = {}
    for ev in r.json():
        for bm in ev.get("bookmakers", []):
            for m in bm.get("markets", []):
                if m["key"] == "h2h":
                    price = {o["name"]: o["price"] for o in m["outcomes"]}
                    out[(norm_team(ev["home_team"]), norm_team(ev["away_team"]))] = (price.get(ev["home_team"]), price.get(ev["away_team"]))
    return out, r.headers.get("x-requests-remaining")


def norm_team(name):
    n = name.lower().replace("los angeles ", "la ")
    return "".join(ch for ch in n if ch.isalnum())


def nba_step(now):
    today = now.astimezone(ET).date()
    season = season_of(today)
    pred_path, res_path = LIVE / f"predictions_{season}.jsonl", LIVE / f"results_{season}.json"
    results = json.loads(res_path.read_text()) if res_path.exists() else {}
    done = {p["id"] for p in read_jsonl(pred_path)}

    todays = []
    for day in (today - timedelta(days=1), today):
        for g in scoreboard(day):
            if g["state"] == "post" and g["season_type"] in (2, 3):
                results[g["id"]] = {"home_pts": g["home_pts"], "away_pts": g["away_pts"], "hw": int(g["home_pts"] > g["away_pts"])}
            if day == today:
                todays.append(g)
    res_path.parent.mkdir(parents=True, exist_ok=True)
    res_path.write_text(json.dumps(results))

    # season type 2 is the regular season, 3 the playoffs; preseason (1) is skipped
    tip = lambda g: datetime.fromisoformat(g["tip"].replace("Z", "+00:00"))
    due = [g for g in todays if g["state"] == "pre" and g["id"] not in done and g["season_type"] in (2, 3)
           and now < tip(g) <= now + timedelta(minutes=LEAD_MIN)]
    log(f"{len(todays)} games today, {len(due)} to predict, {len(results)} results recorded")
    if not due:
        return season

    out, injuries = espn_out()
    model = predict([(g["home"], g["away"]) for g in due], today=today, out=out)
    prices, remaining = odds_now()
    rows = []
    for g, m in zip(due, model):
        ps = shadow_probability(g["home"], g["away"])
        time.sleep(13)                                   # the endpoint allows 5 requests a minute
        oh, oa = prices.get((norm_team(g["home_name"]), norm_team(g["away_name"])), (None, None))
        rows.append({"id": g["id"], "date": str(today), "tip": g["tip"], "home": g["home"], "away": g["away"],
                     "pm": m["p_home"], "ps": ps, "oh": oh, "oa": oa, "predicted_at": now.isoformat(timespec="seconds"),
                     "minutes_before_tip": round((tip(g) - now).total_seconds() / 60),
                     "out_home": m["home_inputs"]["removed_out"], "out_away": m["away_inputs"]["removed_out"],
                     "roster_from": [m["home_inputs"]["roster_from"], m["away_inputs"]["roster_from"]]})
        log(f"{g['away']} at {g['home']}: player model {m['p_home']:.3f}, regression {ps}, price {oh}/{oa}")
    append_jsonl(pred_path, rows)
    append_jsonl(LIVE / f"injuries_{season}.jsonl", [{"time": now.isoformat(timespec="seconds"), "espn": injuries}])
    log(f"odds calls left this month: {remaining}")
    return season


def finland_step(now):
    """Rebuild the Finnish ratings, then log each upcoming game's prediction the first time it appears."""
    py = sys.executable
    subprocess.run([py, "-m", "finland.pipeline"], cwd=DASHBOARD, check=True)
    data = json.loads((DASHBOARD / "site" / "finland.json").read_text(encoding="utf-8"))
    path = LIVE / "finland_predictions.jsonl"
    seen = {(r["when"], r["home"], r["away"]) for r in read_jsonl(path)}
    new = []
    for pool, p in data["pools"].items():
        for u in p["upcoming"]:
            if (u["when"], u["home"], u["away"]) not in seen:
                new.append({**u, "pool": pool, "predicted_at": now.isoformat(timespec="seconds")})
    append_jsonl(path, new)
    log(f"Finland: {len(new)} new predictions logged")
    return DASHBOARD / "site" / "finland.json"


def export_nba(season, out_path):
    """Last season (as the export script writes it) plus this season's logged predictions and results."""
    from research.export_portfolio import main as export_last
    sys.argv = ["export", str(out_path)]
    export_last()
    data = json.loads(out_path.read_text())
    results = json.loads((LIVE / f"results_{season}.json").read_text()) if (LIVE / f"results_{season}.json").exists() else {}
    games = []
    for p in read_jsonl(LIVE / f"predictions_{season}.jsonl"):
        r = results.get(p["id"])
        games.append({"d": p["date"], "t": p["tip"], "h": p["home"], "a": p["away"], "hw": r["hw"] if r else None,
                      "pm": p["pm"], "ps": p["ps"], "oh": p["oh"], "oa": p["oa"]})
    data["live"].update({"season": season, "games": games, "updated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")})
    out_path.write_text(json.dumps(data, separators=(",", ":")))
    log(f"export: {len(games)} {season} games")


def publish(files):
    """Commit the data files to the `data` branch checkout and push. Nothing is pushed when nothing changed."""
    for src in files:
        shutil.copy(src, DATA_WORKTREE / Path(src).name)
    git = lambda *a: subprocess.run(["git", *a], cwd=DATA_WORKTREE, capture_output=True, text=True)
    git("add", "-A")
    if not git("status", "--porcelain").stdout.strip():
        log("publish: nothing changed")
        return
    git("commit", "-m", f"Data {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC")
    r = git("push", "origin", "data")
    log("publish: pushed" if r.returncode == 0 else f"publish failed: {r.stderr.strip()[:200]}")


def main():
    args = set(sys.argv[1:])          # read before the export step, which replaces sys.argv
    now = datetime.now(timezone.utc)
    files = []
    season = nba_step(now)
    nba_json = LIVE / "nba-season.json"
    export_nba(season, nba_json)
    files.append(nba_json)
    if "--finland" in args:
        try:
            files.append(finland_step(now))
        except Exception as e:
            log(f"Finland failed: {e}")
    if "--no-publish" not in args:
        publish(files)


if __name__ == "__main__":
    main()
