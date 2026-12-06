"""
Parse the BoxScoreMatchupsV3 downloads (data/raw/matchups/<season>/<gameId>.json.gz) into one table of pairs:
game_id, season, side (team of the top-level player), player, opponent player, matchup seconds, partial possessions,
player points, team points, FGA, FGM. Output: data/processed/matchups_pairs.csv.gz.
"""
import gzip
import json

import pandas as pd

from research.config import PROCESSED_DIR, RAW_DIR


def main():
    rows = []
    for f in sorted((RAW_DIR / "matchups").glob("20*/00*.json.gz")):
        j = json.loads(gzip.open(f).read())
        b = j.get("boxScoreMatchups") or {}
        for side in ("homeTeam", "awayTeam"):
            t = b.get(side) or {}
            for p in t.get("players", []):
                for m in p.get("matchups", []):
                    s = m["statistics"]
                    rows.append((b["gameId"], f.parent.name, side[:4], t.get("teamTricode"), p["personId"], m["personId"], s["matchupMinutesSort"],
                                 s["partialPossessions"], s["playerPoints"], s["teamPoints"], s["matchupFieldGoalsAttempted"], s["matchupFieldGoalsMade"]))
    d = pd.DataFrame(rows, columns=["game_id", "season", "side", "team", "player", "opp", "sec", "poss", "pts", "team_pts", "fga", "fgm"])
    d.to_csv(PROCESSED_DIR / "matchups_pairs.csv.gz", index=False)
    print(len(d), d.game_id.nunique())


if __name__ == "__main__":
    main()
