"""Paired comparison of two finished walk-forward models: outcome gain (A better = positive) with day-block interval,
per season, Oct-Nov / Dec-Apr, KL to the close, and A's gap to the close. Usage: python -m research.pair A B"""
import sys

import numpy as np
import pandas as pd

from research.kl_screen import boot, kl
from research.walkforward_report import boot_ci, ll, market_table, wide_table


def main(a, b):
    W = wide_table().reset_index()
    y = W.home_win.to_numpy()
    rng = np.random.default_rng(0)
    mk = market_table()
    pc = W.merge(mk[mk.market_src == "close"], on=["date", "home", "away"], how="left").p_market.to_numpy()
    mon = pd.to_datetime(W.date).dt.month.to_numpy()
    s = (W[a].notna() & W[b].notna()).to_numpy()
    g = (ll(y, W[b].to_numpy()) - ll(y, W[a].to_numpy()))[s]
    lo, hi = boot_ci(g, W.date.to_numpy()[s], rng)
    ss = W.season.to_numpy()[s]
    c = s & ~np.isnan(pc)
    gk = kl(pc[c], W[b].to_numpy()[c]) - kl(pc[c], W[a].to_numpy()[c])
    kl_lo, kl_hi = boot(gk, W.date.to_numpy()[c], rng)
    gap = (ll(y, W[a].to_numpy()) - ll(y, pc))[c].mean()
    print(f"{a} vs {b}: {g.mean():+.4f} ({lo:+.4f} to {hi:+.4f}); seasons {[round(g[ss == x].mean(), 4) for x in sorted(set(ss))]}; "
          f"Oct-Nov {g[np.isin(mon[s], [10, 11])].mean():+.4f}, Dec-Apr {g[~np.isin(mon[s], [10, 11])].mean():+.4f}; "
          f"KL {gk.mean():+.4f} ({kl_lo:+.4f} to {kl_hi:+.4f}); {a} pooled {ll(y, W[a].to_numpy())[s].mean():.4f}, gap to close {gap:+.4f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
