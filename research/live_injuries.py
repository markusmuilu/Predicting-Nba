"""
Injury-report inputs for the live season, built in its own NBA_PROCESSED_DIR (run with NBA_LIVE_SEASON=1):
  1. parse the downloaded 2026-27 PDFs (data/injury_pdf), append them to the historical parsed reports in data/processed;
  2. map the new report names to player ids (research/injury_players.map_players), append to the historical map;
  3. injury_snapshots, availability (P(plays)) and availability_features, unchanged, on the combined tables.
Steps 1-2 only touch rows of the live season, so the historical part is byte-identical to data/processed.
Run: NBA_LIVE_SEASON=1 NBA_PROCESSED_DIR=data/processed_live python -m research.live_injuries
"""
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

import research.injury_parse_all as ipa
from research.config import LIVE_SEASON, PROCESSED_DIR, ROOT
from research.injury_players import map_players
from research.injury_reports import team_abbreviations

HIST = ROOT / "data" / "processed"
START = "2026-10-01"


def main():
    ipa.SEASONS = [LIVE_SEASON]
    files = sorted(p for p in ipa.PDF_DIR.glob("*.pdf") if p.name[:10] >= START)
    frames = []
    with ProcessPoolExecutor(8, initializer=ipa._init) as pool:
        for name, df, summary in pool.map(ipa.parse_one, files, chunksize=20):
            if df is not None and not df.empty:
                frames.append(df)
    new = pd.concat(frames, ignore_index=True)
    # Only the live season's reports go through injury_snapshots (all seasons at once needs more memory than the box
    # has free); the historical snapshots are per game and unchanged, so they are appended from data/processed.
    new.to_csv(PROCESSED_DIR / "injury_reports.csv.gz", index=False)
    print(f"parsed {len(files)} live-season files, {len(new):,} rows", flush=True)

    m = map_players(new[["date", "team", "player"]].drop_duplicates(), team_abbreviations())
    oldm = pd.read_csv(HIST / "injury_player_map.csv.gz")
    pd.concat([oldm, m[oldm.columns]], ignore_index=True).to_csv(PROCESSED_DIR / "injury_player_map.csv.gz", index=False)
    print("map:", m.match_method.value_counts().to_dict(), flush=True)

    from research import availability, availability_features, injury_snapshots
    injury_snapshots.main()
    for f, kw in (("injury_snapshot_games.csv", {}), ("injury_snapshots.csv.gz", {"dtype": {"matchup": str}})):
        cur = pd.read_csv(PROCESSED_DIR / f, **kw)
        pd.concat([pd.read_csv(HIST / f, **kw), cur], ignore_index=True).to_csv(PROCESSED_DIR / f, index=False)
    availability.main()
    availability_features.main()


if __name__ == "__main__":
    main()
