"""
Writes the data behind the portfolio's NBA page: one row per 2025-26 test-season game with the main model's
and the shadow model's home-win probability, the result, and the stored Pinnacle prices where they exist.

main    the PyTorch player model on the previous-game roster (player_model_prev)
shadow  logistic regression on the production features (logreg)

The page computes everything else (accuracy, log loss, the 1 euro flat ledger, quarter Kelly) from these rows,
so the same code can run on the live season's rows once they exist.

Run: python -m research.export_portfolio [out_path]
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from research.config import TEST_SEASON
from research.report import KEY, common_games, load_live_history, load_predictions

MAIN, SHADOW = "player_model_prev", "logreg"


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("nba-season.json")
    preds = load_predictions()
    games = common_games({k: preds[k] for k in (MAIN, SHADOW)}, TEST_SEASON).merge(load_live_history(), on=KEY, how="left")
    games = games.sort_values(KEY).reset_index(drop=True)
    rows = []
    for g in games.itertuples():
        priced = g.home_odds == g.home_odds and g.away_odds == g.away_odds
        rows.append({"d": str(g.date)[:10], "h": g.home, "a": g.away, "hw": int(g.home_win),
                     "pm": round(float(getattr(g, f"p_{MAIN}")), 4), "ps": round(float(getattr(g, f"p_{SHADOW}")), 4),
                     "oh": round(float(g.home_odds), 3) if priced else None, "oa": round(float(g.away_odds), 3) if priced else None})
    data = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "backtest": {"season": TEST_SEASON, "games": rows},
        "live": {"season": "2026-27", "opens": "2026-10-20", "games": []},
    }
    out.write_text(json.dumps(data, separators=(",", ":")))
    n_priced = sum(r["oh"] is not None for r in rows)
    print(f"{len(rows)} games, {n_priced} with prices, {rows[0]['d']} to {rows[-1]['d']} -> {out}")


if __name__ == "__main__":
    main()
