"""
Writes the data behind the portfolio's NBA page.

Last season (2025-26) is told from the live record: the logistic regression ran in production and logged a
prediction before each game, from 10 November to the end of the regular season. Each row also carries the PyTorch
player model's probability for the same game from its backtest (trained on earlier seasons, previous-game roster),
so the two can be compared on the same games. The page labels which is live and which is backtest.

Row: d date, h home, a away, hw 1 if home won, ps live regression P(home), pm player model P(home) or null,
     oh / oa decimal prices recorded at the daily run, or null.

Run: python -m research.export_portfolio [out_path]
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from research.config import RESULTS_DIR

HISTORY = Path("data/raw/history_prediction_history.json")
REGULAR_SEASON_END = "2026-04-12"


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("nba-season.json")
    h = pd.DataFrame(json.loads(HISTORY.read_text()))
    h = h[h.prediction.notna() & (h.date <= REGULAR_SEASON_END)].copy()
    # confidence is the probability given to the predicted winner, in percent
    h["ps"] = [c / 100 if p else 1 - c / 100 for p, c in zip(h.prediction, h.confidence)]
    pm = pd.read_csv(RESULTS_DIR / "pred_player_model_previous.csv")
    pm = pm[pm.season == "2025-26"][["date", "home", "away", "p_home"]]
    g = h.merge(pm, left_on=["date", "team", "opponent"], right_on=["date", "home", "away"], how="left")
    g = g.sort_values(["date", "team"])
    rows = []
    for r in g.itertuples():
        priced = r.home_odds == r.home_odds and r.away_odds == r.away_odds
        rows.append({"d": r.date, "h": r.team, "a": r.opponent, "hw": int(bool(r.winner)),
                     "ps": round(float(r.ps), 4), "pm": round(float(r.p_home), 4) if r.p_home == r.p_home else None,
                     "oh": round(float(r.home_odds), 3) if priced else None, "oa": round(float(r.away_odds), 3) if priced else None})
    data = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "backtest": {"season": "2025-26", "games": rows},
        "live": {"season": "2026-27", "opens": "2026-10-20", "games": []},
    }
    out.write_text(json.dumps(data, separators=(",", ":")))
    print(f"{len(rows)} games, {sum(r['pm'] is not None for r in rows)} with the player model, "
          f"{sum(r['oh'] is not None for r in rows)} with prices -> {out}")


if __name__ == "__main__":
    main()
