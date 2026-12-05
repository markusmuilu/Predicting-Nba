"""
Where is the remaining gap to the close? Segments of the walk-forward test games with a historical closing line, for the
best model (both_w12_pr_wide_avail2) and the live-like baseline (both_w12_pr_wide_outonly): month, market favourite
strength, back-to-back, |players-out difference|, total players out, late season. Gap = model minus market log loss,
SE paired per game (games treated as independent, so intervals are a little narrow).
"""
import numpy as np
import pandas as pd

from research.config import PROCESSED_DIR
from research.walkforward_report import ll, market_table, wide_table

MODELS = ["both_w12_pr_wide_avail2", "both_w12_pr_wide_outonly", "main_w4"]


def main():
    W = wide_table().reset_index()
    mk = market_table()
    W = W.merge(mk[mk.market_src == "close"], on=["date", "home", "away"], how="inner")
    av = pd.read_csv(PROCESSED_DIR / "avail_features.csv.gz", dtype={"game_id": str})
    W = W.merge(av[av.cutoff == 60][["game_id", "n_out_home", "n_out_away"]], on="game_id", how="left")
    g = pd.read_csv(PROCESSED_DIR / "dl_games.csv", dtype={"game_id": str})[["game_id"]]
    ctx = np.load(PROCESSED_DIR / "dl_previous_ctx.npy")
    g["b2b_h"], g["b2b_a"] = ctx[:, 0, 1], ctx[:, 1, 1]
    W = W.merge(g, on="game_id", how="left")
    y = W.home_win.to_numpy()
    lm = ll(y, W.p_market.to_numpy())
    fav = np.maximum(W.p_market, 1 - W.p_market)
    mon = pd.to_datetime(W.date).dt.month
    nout = (W.n_out_home - W.n_out_away).abs()
    tot = W.n_out_home + W.n_out_away
    seg = {"all": np.ones(len(W), bool)}
    for k, n in [(10, "Oct"), (11, "Nov"), (12, "Dec"), (1, "Jan"), (2, "Feb"), (3, "Mar"), (4, "Apr")]:
        seg[n] = (mon == k).to_numpy()
    seg.update({"fav < 0.60": (fav < 0.6).to_numpy(), "fav 0.60-0.75": ((fav >= 0.6) & (fav < 0.75)).to_numpy(),
                "fav 0.75-0.85": ((fav >= 0.75) & (fav < 0.85)).to_numpy(), "fav >= 0.85": (fav >= 0.85).to_numpy(),
                "b2b either": ((W.b2b_h > 0) | (W.b2b_a > 0)).to_numpy(), "no b2b": ((W.b2b_h == 0) & (W.b2b_a == 0)).to_numpy(),
                "|out diff| 0": (nout == 0).to_numpy(), "|out diff| 1": (nout == 1).to_numpy(), "|out diff| 2+": (nout >= 2).to_numpy(),
                "total out 0-2": (tot <= 2).to_numpy(), "total out 3-5": tot.between(3, 5).to_numpy(), "total out 6+": (tot >= 6).to_numpy(),
                "Mar-Apr": mon.isin([3, 4]).to_numpy()})
    print(f"{len(W)} games with a close; market log loss {lm.mean():.4f}")
    print("| segment | n | market | " + " | ".join(f"{m} gap (SE)" for m in MODELS) + " |")
    print("|---|---|---|" + "---|" * len(MODELS))
    for k, s in seg.items():
        if s.sum() < 50:
            continue
        cells = []
        for m in MODELS:
            d = ll(y, W[m].to_numpy())[s] - lm[s]
            cells.append(f"{d.mean():+.4f} ({d.std(ddof=1) / np.sqrt(s.sum()):.4f})")
        print(f"| {k} | {s.sum()} | {lm[s].mean():.4f} | " + " | ".join(cells) + " |")
    # share of the total gap per segment for the best model
    d = ll(y, W[MODELS[0]].to_numpy()) - lm
    print("\nshare of the best model's total gap: " + ", ".join(f"{k} {d[seg[k]].sum() / d.sum():.0%}" for k in ("Oct", "Nov", "Dec", "Jan", "Feb", "Mar", "Apr")))


if __name__ == "__main__":
    main()
