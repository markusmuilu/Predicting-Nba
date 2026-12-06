"""
What is the April gap? Best model's gap to the close in Mar-Apr split by standings state (either team eliminated or
locked, from research.standings_variants) and by last 10 days of the regular season.
"""
import numpy as np
import pandas as pd

from research.config import PROCESSED_DIR
from research.standings_variants import standings_features
from research.walkforward_report import ll, market_table, wide_table

M = "both_w12_pr_wide_avail2"


def main():
    W = wide_table().reset_index()
    mk = market_table()
    W = W.merge(mk[mk.market_src == "close"], on=["date", "home", "away"], how="inner")
    g = pd.read_csv(PROCESSED_DIR / "dl_games.csv", dtype={"game_id": str})
    sf = standings_features(g)
    # raw flags: recompute per team is in diffs; use |elim_diff|>0 or |lock_diff|>0 as "one side has nothing to play for"
    W = W.merge(sf, on="game_id", how="left")
    d = pd.to_datetime(W.date)
    last = W.groupby("season").date.transform("max")
    W["days_left"] = (pd.to_datetime(last) - d).dt.days
    y = W.home_win.to_numpy()
    gap = ll(y, W[M].to_numpy()) - ll(y, W.p_market.to_numpy())
    late = d.dt.month.isin([3, 4]).to_numpy()
    segs = {"Mar-Apr all": late,
            "Mar-Apr, one side eliminated or locked": late & ((W.elim_diff.abs() > 0) | (W.lock_diff.abs() > 0)).to_numpy(),
            "Mar-Apr, both sides still at stake": late & (W.elim_diff == 0).to_numpy() & (W.lock_diff == 0).to_numpy(),
            "last 10 days": (W.days_left <= 9).to_numpy(), "last 4 days": (W.days_left <= 3).to_numpy(),
            "Apr, days_left > 9": (d.dt.month == 4).to_numpy() & (W.days_left > 9).to_numpy()}
    print("| segment | n | gap (SE) | share of total gap |\n|---|---|---|---|")
    for k, s in segs.items():
        print(f"| {k} | {s.sum()} | {gap[s].mean():+.4f} ({gap[s].std(ddof=1) / np.sqrt(s.sum()):.4f}) | {gap[s].sum() / gap.sum():.0%} |")


if __name__ == "__main__":
    main()
