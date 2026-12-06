"""
Distance to the close as a research screening metric (Fable review 6 Dec): KL(close || model) per game, averaged.
Paired differences of KL between two models have intervals several times narrower than outcome log loss, because the
outcome coin flip is removed. Research instrument only: it rewards agreeing with the market, which is not the goal,
so any adoption still needs the outcome rule. Intervals by resampling game days and, more conservative, team-seasons
(home team-season blocks).
"""
import numpy as np
import pandas as pd

from research.walkforward_report import ll, market_table, wide_table

PAIRS = [("both_w12_pr_wide_avail2", "both_w12_pr_wide_outonly"), ("both_w12_pr_wide_avail2", "both_w12_pr_wide"),
         ("both_w12_pr_wide_avail2", "main_w4"), ("both_w12_pr_wide_avail2", "hf_w12_pr_wide_avail2"),
         ("both_w12_pr_wide_avail2_wm", "both_w12_pr_wide_avail2"), ("both_w12_pr_wide_avail2_mg", "both_w12_pr_wide_avail2"),
         ("hf_w12_pr_wide_avail2_wm", "hf_w12_pr_wide_avail2"), ("hf_w12_pr_wide_avail2_mg", "hf_w12_pr_wide_avail2"),
         ("logreg_w12_avail2", "logreg_w12"), ("main_w12", "main_w4"), ("main_w12_dist50", "main_w12")]


def kl(pc, pm):
    pc, pm = np.clip(pc, 1e-6, 1 - 1e-6), np.clip(pm, 1e-6, 1 - 1e-6)
    return pc * np.log(pc / pm) + (1 - pc) * np.log((1 - pc) / (1 - pm))


def boot(g, groups, rng, n=2000):
    u, inv = np.unique(groups, return_inverse=True)
    s, c = np.bincount(inv, g), np.bincount(inv)
    dr = rng.integers(0, len(u), (n, len(u)))
    m = s[dr].sum(1) / c[dr].sum(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def main():
    W = wide_table().reset_index()
    mk = market_table()
    W = W.merge(mk[mk.market_src == "close"], on=["date", "home", "away"], how="inner")
    y = W.home_win.to_numpy()
    pc = W.p_market.to_numpy()
    rng = np.random.default_rng(0)
    ts = (W.season + W.home).to_numpy()
    models = [c for c in W.columns if c not in ("game_id", "date", "season", "home", "away", "home_win", "p_market", "market_src")]
    print("| model | KL to close | outcome gap to close |\n|---|---|---|")
    for m in sorted(models, key=lambda m: kl(pc, W[m].to_numpy()).mean() if W[m].notna().all() else 9):
        if W[m].isna().any():
            continue
        print(f"| {m} | {kl(pc, W[m].to_numpy()).mean():.4f} | {(ll(y, W[m].to_numpy()) - ll(y, pc)).mean():+.4f} |")
    print("\n| A vs B | KL gain (A closer) | day CI | team-season CI | outcome gain | day CI | team-season CI |\n|---|---|---|---|---|---|---|")
    for a, b in PAIRS:
        if a not in W or b not in W:
            continue
        s = (W[a].notna() & W[b].notna()).to_numpy()
        gk = (kl(pc, W[b].to_numpy()) - kl(pc, W[a].to_numpy()))[s]
        go = (ll(y, W[b].to_numpy()) - ll(y, W[a].to_numpy()))[s]
        d, t = W.date.to_numpy()[s], ts[s]
        f = lambda x: "{:+.4f} to {:+.4f}".format(*x)
        print(f"| {a} vs {b} | {gk.mean():+.4f} | {f(boot(gk, d, rng))} | {f(boot(gk, t, rng))} | {go.mean():+.4f} | {f(boot(go, d, rng))} | {f(boot(go, t, rng))} |")


if __name__ == "__main__":
    main()
