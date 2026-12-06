"""
Extra game-level inputs for the networks (model suffix _plus), from the screens that passed or nearly passed on 6 Dec:
  opp_luck   opponent three-point luck, home minus away / 10      (research/luck_variants.py, +0.0007, 5/5)
  unc_diff   rating uncertainty (inexperience), home minus away    (research/uncertainty_variants.py, +0.0010, 5/5)
  top3_shift top-3 players' minute share, last 5 vs season          (research/rotation_variants.py, +0.0006, 5/5)
All point-in-time. Written to <PROCESSED_DIR>/extra_wide.csv.gz, one row per game in dl_games order, 0 when missing.
"""
import pandas as pd

from research.config import PROCESSED_DIR
from research.luck_variants import team_luck
from research.rotation_variants import load_logs
from research.uncertainty_variants import team_unc


def main():
    g = pd.read_csv(PROCESSED_DIR / "dl_games.csv", dtype={"game_id": str})[["game_id", "home", "away"]]
    lk, un = team_luck(), team_unc(load_logs())
    for tf, col, scale in ((lk[["game_id", "team", "opp_luck"]], "opp_luck", 10.0), (un, "unc", 1.0)):
        g = g.merge(tf.rename(columns={"team": "home", col: col + "_h"}), on=["game_id", "home"], how="left")
        g = g.merge(tf.rename(columns={"team": "away", col: col + "_a"}), on=["game_id", "away"], how="left")
        g[col + "_d"] = (g[col + "_h"] - g[col + "_a"]) / scale
    rot = pd.read_csv(PROCESSED_DIR / "rotation_features.csv.gz", dtype={"game_id": str})[["game_id", "top3_shift"]]
    g = g.merge(rot, on="game_id", how="left")
    out = pd.DataFrame({"game_id": g.game_id, "opp_luck": g.opp_luck_d, "unc_diff": g.unc_d, "top3_shift": g.top3_shift}).fillna(0)
    out.to_csv(PROCESSED_DIR / "extra_wide.csv.gz", index=False)
    print(out.describe().round(3))


if __name__ == "__main__":
    main()
