"""
ESPN odds logger on the box (set up 6 Dec 2026 at Markus's request). Free, no key, does not touch the Odds API quota.

Why: the fair test of the model against the market needs the price that was available when the prediction was made.
ESPN's history keeps only the open and the close, so the prices in between must be recorded as they happen.

Every 10 minutes (cron), for each NBA game on ESPN's scoreboard for today and tomorrow (US dates), take a snapshot of
every book's moneyline and spread (open, current, close) at each cutoff that has passed and not been taken yet:
T-12h, T-6h, T-3h, T-90, T-60 (the shadow model's prediction time), T-30, T-15, and T+3h (the close, filled in by
then), and ESPN's BPI Matchup Predictor (its own model) at the same moments. A cutoff may be taken up to 3 hours late, never early. Output: one JSON line per snapshot in
~/.local/share/nba-espn-odds/<YYYY-MM>.jsonl, with state in state.json so nothing is duplicated after a restart.
Telegram note only when a run fails three times in a row.
"""
import datetime as dt, json, pathlib, subprocess, time, urllib.request

SUM = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary?event={}"
SB = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={}"
OD = "https://sports.core.api.espn.com/v2/sports/basketball/leagues/nba/events/{0}/competitions/{0}/odds"
OUT = pathlib.Path.home() / ".local/share/nba-espn-odds"
NOTIFY = str(pathlib.Path.home() / "claude-runner/notify.sh")
CUTOFFS = {"T-720": -720, "T-360": -360, "T-180": -180, "T-90": -90, "T-60": -60, "T-30": -30, "T-15": -15, "T+180": 180}
LATE = 180


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


def side(o):
    def ml(x):
        m = (x or {}).get("moneyLine") or {}
        return m.get("american") or m.get("alternateDisplayValue")

    def ps(x):
        return ((x or {}).get("pointSpread") or {}).get("value")
    return {"ml": o.get("moneyLine"), "open": ml(o.get("open")), "close": ml(o.get("close")), "current": ml(o.get("current")),
            "open_spread": ps(o.get("open")), "close_spread": ps(o.get("close"))}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sf = OUT / "state.json"
    st = json.loads(sf.read_text()) if sf.exists() else {"done": {}, "fails": 0}
    now = dt.datetime.now(dt.timezone.utc)
    try:
        us = (now - dt.timedelta(hours=6)).date()
        events = []
        for d in (us - dt.timedelta(days=1), us, us + dt.timedelta(days=1)):
            events += get(SB.format(f"{d:%Y%m%d}")).get("events", [])
        n = 0
        for e in events:
            tip = dt.datetime.fromisoformat(e["date"].replace("Z", "+00:00"))
            mins = (now - tip).total_seconds() / 60
            due = [k for k, off in CUTOFFS.items() if off <= mins <= off + LATE and k not in st["done"].get(e["id"], [])]
            if not due:
                continue
            c = e["competitions"][0]
            teams = {t["homeAway"]: t["team"]["abbreviation"] for t in c["competitors"]}
            od = get(OD.format(e["id"]))
            books = [{"provider": it.get("provider", {}).get("name"), "spread": it.get("spread"),
                      "home": side(it.get("homeTeamOdds", {})), "away": side(it.get("awayTeamOdds", {}))} for it in od.get("items", [])]
            try:    # ESPN's own model (BPI Matchup Predictor), a second benchmark next to the book prices
                pr = get(SUM.format(e["id"])).get("predictor") or {}
                bpi = float(pr["homeTeam"]["gameProjection"]) / 100 if pr.get("homeTeam", {}).get("gameProjection") else None
            except Exception:
                bpi = None
            rec = {"taken_utc": now.isoformat(timespec="seconds"), "cutoffs": due, "minutes_from_tip": round(mins, 1), "id": e["id"],
                   "tip_utc": e["date"], "home": teams.get("home"), "away": teams.get("away"), "status": c.get("status", {}).get("type", {}).get("name"), "bpi_home": bpi, "books": books}
            with open(OUT / f"{now:%Y-%m}.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            st["done"].setdefault(e["id"], []).extend(due)
            n += 1
            time.sleep(0.5)
        keep = {i for i in (e["id"] for e in events)}
        st["done"] = {k: v for k, v in st["done"].items() if k in keep}
        st["fails"] = 0
    except Exception as ex:
        st["fails"] = st.get("fails", 0) + 1
        if st["fails"] == 3:
            subprocess.run([NOTIFY, f"NBA ESPN odds logger: kolme epaonnistunutta ajoa putkeen ({type(ex).__name__})."], check=False)
        sf.write_text(json.dumps(st))
        raise
    sf.write_text(json.dumps(st))


if __name__ == "__main__":
    main()
