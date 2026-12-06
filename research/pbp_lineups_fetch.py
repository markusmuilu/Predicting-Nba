"""
Download season lineup totals per team from api.pbpstats.com (free, public), for a RAPM-type player value from the
previous season. One request at a time with a pause, resumable: data/raw/pbp_lineups/<season>_<teamid>.json.
"""
import json
import time
import urllib.request

from research.config import RAW_DIR

TEAMS = [1610612737 + i for i in range(30)]
SEASONS = [f"{y}-{str(y + 1)[2:]}" for y in range(2011, 2026)]
OUT = RAW_DIR / "pbp_lineups"


def main():
    OUT.mkdir(exist_ok=True)
    for s in reversed(SEASONS):
        for t in TEAMS:
            f = OUT / f"{s}_{t}.json"
            if f.exists():
                continue
            url = f"https://api.pbpstats.com/get-totals/nba?Season={s}&SeasonType=Regular%2BSeason&Type=Lineup&TeamId={t}"
            for attempt in range(4):
                try:
                    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-script"}), timeout=180) as r:
                        j = json.loads(r.read())
                    rows = [{k: x.get(k) for k in ("EntityId", "Minutes", "PlusMinus", "OffPoss", "DefPoss", "Points", "OpponentPoints")} for x in j["multi_row_table_data"]]
                    f.write_text(json.dumps(rows))
                    print(s, t, len(rows), flush=True)
                    break
                except Exception as e:
                    print(s, t, "error", e, flush=True)
                    time.sleep(30 * (attempt + 1))
            time.sleep(3)


if __name__ == "__main__":
    main()
