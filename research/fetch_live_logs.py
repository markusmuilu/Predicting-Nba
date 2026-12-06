"""Refetch the season in progress (team and player logs, nba_api) for the shadow model. Run with NBA_LIVE_SEASON=1."""
from research.config import LIVE_SEASON
from research.fetch import nba_game_log

if __name__ == "__main__":
    for mode in ("T", "P"):
        print(mode, len(nba_game_log(LIVE_SEASON, mode)))
