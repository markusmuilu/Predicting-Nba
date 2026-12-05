"""
Early odds snapshot on the box (set up 06 Dec 2026 at Markus's request), for CLV (closing line value) later:
the prices we could have had hours or a day before tip, to set against the prices at prediction time and at close.

One Odds API call per run (h2h, region eu, decimal: 1 credit; every upcoming NBA game with a price comes back), saved
gzipped with the quota headers. Cron 10:05 and 22:05 Helsinki, about 60 credits a month. Not on Fly, not in the live
pipeline. The key is read from ~/.config/nba-odds/odds.env (mode 600) and never printed or sent anywhere.
Telegram note only on failure or when fewer than 100 credits remain.
"""
import datetime as dt, gzip, json, pathlib, subprocess, sys, urllib.parse, urllib.request

KEY_FILE = pathlib.Path.home() / ".config/nba-odds/odds.env"
OUT = pathlib.Path.home() / ".local/share/nba-odds-early/snapshots"
NOTIFY = str(pathlib.Path.home() / "claude-runner/notify.sh")
URL = "https://api.the-odds-api.com/v4/sports/basketball_nba/odds"


def notify(text):
    subprocess.run([NOTIFY, text], check=False)


def main():
    key = None
    for line in KEY_FILE.read_text().splitlines():
        if line.startswith("ODDS_API_KEY="):
            key = line.split("=", 1)[1].strip().strip('"')
    if not key:
        notify("NBA early odds: avain puuttuu tiedostosta ~/.config/nba-odds/odds.env, snapshot ohitettu.")
        return 1
    q = urllib.parse.urlencode({"apiKey": key, "regions": "eu", "markets": "h2h", "oddsFormat": "decimal", "dateFormat": "iso"})
    now = dt.datetime.now(dt.timezone.utc)
    try:
        with urllib.request.urlopen(f"{URL}?{q}", timeout=60) as r:
            body = r.read()
            used, remaining = r.headers.get("x-requests-used"), r.headers.get("x-requests-remaining")
    except Exception as e:  # message without the URL, so the key never reaches a log or Telegram
        notify(f"NBA early odds: snapshot epaonnistui ({type(e).__name__}).")
        return 1
    games = json.loads(body)
    OUT.mkdir(parents=True, exist_ok=True)
    rec = {"fetched_at": now.isoformat(), "requests_used": used, "requests_remaining": remaining, "games": games}
    path = OUT / f"{now:%Y-%m-%dT%H%M}Z.json.gz"
    path.write_bytes(gzip.compress(json.dumps(rec).encode()))
    with open(OUT.parent / "log.csv", "a") as f:
        f.write(f"{now.isoformat()},{len(games)},{used},{remaining}\n")
    if remaining is not None and int(float(remaining)) < 100:
        notify(f"NBA early odds: Odds API -kiintiota jaljella {remaining}.")
    print(f"{now.isoformat()} games {len(games)} used {used} remaining {remaining}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
