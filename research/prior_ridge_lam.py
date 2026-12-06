"""
Follow-up to research/prior_ridge.py: stronger priors (lam 100, 300, 1000) and a fair choice of lam per fold by the
validation season's log loss (the logreg screen picks C the same way), so the test seasons never choose lam.
"""
import numpy as np
import pandas as pd

import research.prior_ridge as pr
from research.avail_variants import C_GRID
from research.config import PROCESSED_DIR
from research.fetch import nba_game_log
from research.kl_screen import boot, kl
from research.player_ratings import prepare, usable_seasons
from research.walkforward import SCALARS, TEST_SEASONS, prev_season, scalar_table, train_seasons
from research.walkforward_report import boot_ci, ll, market_table
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler


def fit_val(df, cols):
    """Per test season: (validation log loss, test predictions) with C chosen on validation."""
    res = {}
    for test in TEST_SEASONS:
        v = prev_season(test)
        tr = df.sstart.isin(train_seasons(v, 12)).to_numpy()
        va, te = (df.season == v).to_numpy(), (df.season == test).to_numpy()
        sc = StandardScaler().fit(df.loc[tr, cols])
        X, y = sc.transform(df[cols]), df.home_win.to_numpy()
        best = None
        for C in C_GRID:
            m = LogisticRegression(C=C, max_iter=3000).fit(X[tr], y[tr])
            l = ll(y[va], m.predict_proba(X[va])[:, 1]).mean()
            if best is None or l < best[0]:
                best = (l, m)
        res[test] = (best[0], te, best[1].predict_proba(X[te])[:, 1])
    return res


def main():
    seasons = usable_seasons()
    games, rosters, n = prepare(seasons)
    plog = pd.concat([nba_game_log(s, "P") for s in seasons], ignore_index=True)
    plog = plog[plog["MIN"].fillna(0) > 0]
    pr.pid_of = np.array(list(dict.fromkeys(plog["PLAYER_ID"])))
    box = pr.box_arrays(seasons, None)
    S3 = np.load(PROCESSED_DIR / "snap_p3.npy", mmap_mode="r")
    beta17 = np.asarray(S3[int(np.where(games.season == "2016-17")[0].max()) + 1])
    early = plog[plog.SEASON_ID.astype(str).str[-4:].astype(int) <= 2016]
    agg = early.groupby("PLAYER_ID")[pr.STATS + ["MIN"]].sum()
    idx = {p: k for k, p in enumerate(pr.pid_of)}
    agg = agg[agg.MIN >= 1500]
    X = agg[pr.STATS].to_numpy() / agg.MIN.to_numpy()[:, None] * 36
    spm = Ridge(alpha=1.0).fit(X, beta17[[idx[p] for p in agg.index]], sample_weight=agg.MIN.to_numpy())
    low = early.groupby("PLAYER_ID").MIN.sum(); low = low[(low > 100) & (low < 1500)]
    repl = float(np.average(beta17[[idx[p] for p in low.index]], weights=low.to_numpy()))
    listed = pd.read_pickle(PROCESSED_DIR / "avail_listed.pkl")
    listed = listed[(listed.cutoff == 60) & (listed.status == "Out")][["game_id", "player_id"]].dropna()
    out_set = set(zip(listed.game_id.astype(str).str.zfill(10), listed.player_id.astype(int)))
    old = pd.read_csv(PROCESSED_DIR / "prior_ridge.csv.gz", dtype={"game_id": str})
    for lam in (100.0, 300.0, 1000.0):
        old[f"pri{int(lam)}"] = pr.run(games, rosters, box, n, spm.coef_, spm.intercept_, repl, out_set, lam=lam) / 5
        print(f"lam {lam} done", flush=True)
    old.to_csv(PROCESSED_DIR / "prior_ridge.csv.gz", index=False)

    base = scalar_table().dropna(subset=SCALARS).reset_index(drop=True)
    av = pd.read_csv(PROCESSED_DIR / "avail_features.csv.gz", dtype={"game_id": str})
    d = base.merge(av[av.cutoff == 60].drop(columns=["season", "g"]), on="game_id", how="left")
    ok = d.a1_home.notna()
    d.loc[ok, "p1_prev"] = (d.a1_home - d.a1_away)[ok] / 100.0
    d.loc[ok, "p3_prev"] = (d.a3_home - d.a3_away)[ok] / 5.0
    d["min_lost"] = (d.min_lost_home - d.min_lost_away).fillna(0)
    d["n_out"] = (d.n_out_home - d.n_out_away).fillna(0)
    d = d.merge(old, on="game_id", how="left")
    lams = ["pri10", "pri30", "pri100", "pri300", "pri1000"]
    for c in lams:
        d[c] = d[c].fillna(d.p3_prev)
    cols0 = SCALARS + ["min_lost", "n_out"]
    y = d.home_win.to_numpy()
    R0 = fit_val(d, cols0)
    p0 = np.full(len(d), np.nan)
    for test, (_, te, p) in R0.items():
        p0[te] = p
    R = {c: fit_val(d, cols0 + [c]) for c in lams}
    t = ~np.isnan(p0)
    mk = market_table()
    mm = d[["date", "home", "away"]].merge(mk[mk.market_src == "close"], on=["date", "home", "away"], how="left").p_market.to_numpy()
    cc = t & ~np.isnan(mm)
    rng = np.random.default_rng(0)
    mon = pd.to_datetime(d.date).dt.month.to_numpy()
    rows = {}
    for c in lams:
        p = np.full(len(d), np.nan)
        for test, (_, te, pp) in R[c].items():
            p[te] = pp
        rows[c] = p
    # fair: per fold, the lam with the best validation log loss
    pf = np.full(len(d), np.nan)
    chosen = {}
    for test in TEST_SEASONS:
        c = min(lams, key=lambda c: R[c][test][0])
        chosen[test] = c
        pf[R[c][test][1]] = R[c][test][2]
    rows["lam chosen per fold on validation"] = pf
    print("chosen per fold:", chosen)
    print("| variant | outcome gain | interval | seasons > 0 | Oct-Nov | Dec-Apr | KL gain | KL interval |\n|---|---|---|---|---|---|---|---|")
    for name, p in rows.items():
        g = (ll(y, np.where(t, p0, .5)) - ll(y, np.where(t, p, .5)))[t]
        lo, hi = boot_ci(g, d.date.to_numpy()[t], rng)
        ss = d.season.to_numpy()[t]
        pos = sum(g[ss == s].mean() > 0 for s in TEST_SEASONS)
        gk = kl(mm[cc], p0[cc]) - kl(mm[cc], p[cc])
        kl_lo, kl_hi = boot(gk, d.date.to_numpy()[cc], rng)
        print(f"| + {name} | {g.mean():+.4f} | {lo:+.4f} to {hi:+.4f} | {pos}/5 | {g[np.isin(mon[t], [10, 11])].mean():+.4f} | {g[~np.isin(mon[t], [10, 11])].mean():+.4f} | {gk.mean():+.4f} | {kl_lo:+.4f} to {kl_hi:+.4f} |", flush=True)


if __name__ == "__main__":
    main()
