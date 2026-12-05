"""
Settling check suggested by the second Fable review: how much does availability v2 add over what the live model already
does (drop listed Out players)? Paired per game, both_w12_pr_wide_avail2 vs both_w12_pr_wide_outonly (and the hf pair),
pooled, by test season, by period and by |players-out difference|, on games with a historical closing line, plus the
gap to the close for each.
"""
import numpy as np
import pandas as pd

from research.config import PROCESSED_DIR
from research.walkforward_report import boot_ci, ll, market_table, wide_table

PAIRS = [("both_w12_pr_wide_avail2", "both_w12_pr_wide_outonly"), ("hf_w12_pr_wide_avail2", "hf_w12_pr_wide_outonly"),
         ("both_w12_pr_wide_outonly", "both_w12_pr_wide")]


def main():
    W = wide_table().reset_index()
    mk = market_table()
    mk = mk[mk.market_src == "close"]
    W = W.merge(mk, on=["date", "home", "away"], how="inner")
    av = pd.read_csv(PROCESSED_DIR / "avail_features.csv.gz", dtype={"game_id": str})
    av = av[av.cutoff == 60][["game_id", "n_out_home", "n_out_away"]]
    W = W.merge(av, on="game_id", how="left")
    W["nout"] = (W.n_out_home - W.n_out_away).abs().fillna(0)
    y = W.home_win.to_numpy()
    rng = np.random.default_rng(0)
    lm = ll(y, W.p_market.to_numpy())
    mon = pd.to_datetime(W.date).dt.month
    print(f"{len(W)} test games with a closing line; market log loss {lm.mean():.4f}")
    for a, b in PAIRS:
        if a not in W or b not in W:
            print(f"missing {a} or {b}")
            continue
        k = W[a].notna() & W[b].notna()
        d = (ll(y, W[b].to_numpy()) - ll(y, W[a].to_numpy()))[k]
        lo, hi = boot_ci(d, W.date.to_numpy()[k], rng)
        ss = W.season[k].to_numpy()
        per = {s: round(float(d[ss == s].mean()), 4) for s in sorted(set(ss))}
        print(f"\n{a} minus {b} (positive = {a} better): {d.mean():+.4f} ({lo:+.4f} to {hi:+.4f}), seasons {per}")
        mk_ = mon[k].to_numpy()
        print(f"  Oct-Nov {d[np.isin(mk_, [10, 11])].mean():+.4f}  Dec-Apr {d[np.isin(mk_, [12, 1, 2, 3, 4])].mean():+.4f}")
        no = W.nout[k].to_numpy()
        for lab, sel in (("|n_out diff| 0", no == 0), ("1", no == 1), ("2+", no >= 2)):
            print(f"  {lab}: n={sel.sum()} {d[sel].mean():+.4f}")
        for m in (a, b):
            print(f"  gap to close {m}: {(ll(y, W[m].to_numpy())[k] - lm[k]).mean():+.4f}")


if __name__ == "__main__":
    main()
