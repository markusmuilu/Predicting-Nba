"""
ESPN odds logger on the box (set up 6 Dec 2026 at Markus's request). Free, no key, does not touch the Odds API quota.

Why: the fair test of the model against the market needs the price that was available when the prediction was made.
ESPN's history keeps only the open and the close, so the prices in between must be recorded as they happen.

Every 10 minutes (cron), for each NBA game on ESPN's scoreboard for today and tomorrow (US dates), take a snapshot of
every book's moneyline and spread (open, current, close) at each cutoff that has passed and not been taken yet:
T-12h, T-6h, T-3h, T-90, T-60 (the shadow model's prediction time), T-30, T-15, and T+3h (the close, filled in by
then), ESPN's BPI Matchup Predictor (its own model) and Veikkaus's winner odds (public OpenBet API, no login) at the same moments. A cutoff may be taken up to 3 hours late, never early. Output: one JSON line per snapshot in
~/.local/share/nba-espn-odds/<YYYY-MM>.jsonl, with state in state.json so nothing is duplicated after a restart.
ESPN's injury list is also kept every 10 minutes when it changes (injuries_<YYYY-MM>.jsonl).
Telegram note only when a run fails three times in a row.
"""
import datetime as dt, gzip, json, pathlib, subprocess, time, urllib.request

SUM = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary?event={}"
SB = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={}"
OD = "https://sports.core.api.espn.com/v2/sports/basketball/leagues/nba/events/{0}/competitions/{0}/odds"
OUT = pathlib.Path.home() / ".local/share/nba-espn-odds"
NOTIFY = str(pathlib.Path.home() / "claude-runner/notify.sh")
VK = "https://vedot-icasino.veikkaus.fi/api/openbet/content/event-list?{}&channel=I&lang=fi-FI"
CUTOFFS = {"T-720": -720, "T-360": -360, "T-180": -180, "T-90": -90, "T-60": -60, "T-30": -30, "T-15": -15, "T+180": 180}
LATE = 180


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        body = r.read()
    if body[:2] == b"\x1f\x8b":      # Veikkaus answers gzipped even unasked
        body = gzip.decompress(body)
    return json.loads(body)


def vk_events():
    """Veikkaus (OpenBet, public, no login): upcoming NBA events (drilldown tag 425) keyed by (tip UTC, home nickname)."""
    q = "drilldownTagIds=425&eventSortsIncluded=MTCH&excludeResultedEvents=true&excludeEventsWithNoMarkets=true"
    ev = get(VK.format(q))["data"]["events"]
    out = {}
    for e in ev:
        home = next((t["name"] for t in e.get("teams", []) if t.get("side") == "HOME"), e["name"].split(" v ")[0])
        out[(e["startTime"][:16], home.split()[-1].lower())] = e["id"]
    return out


def vk_moneyline(event_id):
    """Veikkaus decimal odds for the winner market incl. overtime (groupCode MONEY_LINE): (home, away)."""
    q = f"eventIds={event_id}&eventSortsIncluded=MTCH&useMarketGroupCodeCombis=true&marketGroupCodeCombiId=50&includeChildMarkets=true"
    ev = get(VK.format(q))["data"]["events"]
    for m in (ev[0].get("markets") or []) if ev else []:
        if m.get("groupCode") == "MONEY_LINE" and m.get("status") == "ACTIVE":
            pr = {o["subType"]: (o.get("prices") or [{}])[0].get("decimal") for o in m.get("outcomes", [])}
            return pr.get("H"), pr.get("A")
    return None, None


def side(o):
    def ml(x):
        m = (x or {}).get("moneyLine") or {}
        return m.get("american") or m.get("alternateDisplayValue")

    def ps(x):
        return ((x or {}).get("pointSpread") or {}).get("value")
    return {"ml": o.get("moneyLine"), "open": ml(o.get("open")), "close": ml(o.get("close")), "current": ml(o.get("current")),
            "open_spread": ps(o.get("open")), "close_spread": ps(o.get("close"))}


INJ = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"


def espn_injuries(now):
    """ESPN's injury list (one call, every team), kept only when it changed: ESPN keeps no history, so this is the only
    way to compare later whether ESPN or the official report (archived every 15 min) showed an Out first."""
    import hashlib
    d = get(INJ)
    rows = []
    for t in d.get("injuries", []):
        for i in t.get("injuries", []):
            a = i.get("athlete", {})
            rows.append({"team": t.get("displayName"), "player": a.get("displayName"), "status": i.get("status"),
                         "date": i.get("date"), "short": (i.get("shortComment") or "")[:200]})
    rows.sort(key=lambda r: (r["team"] or "", r["player"] or ""))
    h = hashlib.sha1(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    hf = OUT / "injuries_last_hash.txt"
    if hf.exists() and hf.read_text() == h:
        return
    with open(OUT / f"injuries_{now:%Y-%m}.jsonl", "a") as f:
        f.write(json.dumps({"taken_utc": now.isoformat(timespec="seconds"), "rows": rows}) + "\n")
    hf.write_text(h)


def am_due(now, tip, done):
    """'AM': one snapshot of the coming games at 06:00-06:20 New York time, the minute the shadow model makes its morning
    prediction (06:00 ET plus its run time), so the morning stage has a market price from the same moment."""
    from zoneinfo import ZoneInfo
    et = now.astimezone(ZoneInfo("America/New_York"))
    return "AM" not in done and et.hour == 6 and et.minute < 20 and dt.timedelta(0) < tip - now < dt.timedelta(hours=30)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        espn_injuries(dt.datetime.now(dt.timezone.utc))
    except Exception:
        pass
    sf = OUT / "state.json"
    st = json.loads(sf.read_text()) if sf.exists() else {"done": {}, "fails": 0}
    now = dt.datetime.now(dt.timezone.utc)
    try:
        us = (now - dt.timedelta(hours=6)).date()
        events = []
        for d in [us + dt.timedelta(days=k) for k in (-1, 0, 1, 2, 3)]:   # +2, +3 only to catch when the line first appears
            events += get(SB.format(f"{d:%Y%m%d}")).get("events", [])
        n = 0
        vk = None
        for e in events:
            tip = dt.datetime.fromisoformat(e["date"].replace("Z", "+00:00"))
            mins = (now - tip).total_seconds() / 60
            # T+180 (the book's close) stays due for a day, so a box outage only delays it; pre-game cutoffs are not back-filled
            done = st["done"].get(e["id"], [])
            due = ["AM"] if am_due(now, tip, done) else []
            # FIRST: the first tick at which ESPN's scoreboard shows a line for the game (when the market opens)
            if "FIRST" not in done and (e["competitions"][0].get("odds") or []) and mins < 0:
                due.append("FIRST")
            due += [k for k, off in CUTOFFS.items() if off <= mins <= off + (1440 if k == "T+180" else LATE) and k not in st["done"].get(e["id"], [])]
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
            vk_home = vk_away = None
            try:    # Veikkaus price at the same moment (bigger margin expected; for the Finnish comparison)
                if vk is None:
                    vk = vk_events()
                hname = next(t["team"].get("displayName", "") for t in c["competitors"] if t["homeAway"] == "home")
                vid = vk.get((tip.strftime("%Y-%m-%dT%H:%M"), hname.split()[-1].lower()))
                if vid:
                    vk_home, vk_away = vk_moneyline(vid)
            except Exception:
                vk = vk or {}
            rec = {"taken_utc": now.isoformat(timespec="seconds"), "cutoffs": due, "minutes_from_tip": round(mins, 1), "id": e["id"],
                   "tip_utc": e["date"], "home": teams.get("home"), "away": teams.get("away"), "status": c.get("status", {}).get("type", {}).get("name"), "bpi_home": bpi, "veikkaus": {"home": vk_home, "away": vk_away}, "books": books}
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
