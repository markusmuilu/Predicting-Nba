"""
Player ratings for the live season with the settings chosen in research (results/ratings_chosen.json), no re-tuning:
writes <PROCESSED_DIR>/player_ratings.csv like ratings_experiment's export. Run with NBA_LIVE_SEASON=1 and its own
NBA_PROCESSED_DIR; NBA_RESULTS_DIR must hold a copy of ratings_chosen.json (rating_snapshots reads it from there).
"""
import json

from research.config import PROCESSED_DIR, ROOT
from research.player_ratings import prepare, run_player_elo, run_ridge_margin


def main():
    chosen = json.loads((ROOT / "research/results/ratings_chosen.json").read_text())
    games, rosters, n = prepare()
    dp, da, _ = run_player_elo(games, rosters, n, **chosen["p1_player_elo"])
    pp, pa = run_ridge_margin(games, rosters, n, **chosen["p3_ridge_margin"])
    out = games[["game_id", "date", "season", "home", "away", "home_win"]].assign(p1_prev=dp, p1_act=da, p3_prev=pp, p3_act=pa)
    out.to_csv(PROCESSED_DIR / "player_ratings.csv", index=False)
    print("player_ratings", len(out), "games, last", out.date.max())


if __name__ == "__main__":
    main()
