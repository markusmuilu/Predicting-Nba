"""
Availability model variants, scored on the walk-forward with the 7-scalar logistic regression (seconds per run), as a
cheap screen before the networks. Each variant changes how the official injury report enters; everything else is the
logreg_w12 setup (12 seasons, C on the validation season). Gain = logreg_w12 minus variant, per game, pooled over the
five test seasons, 95 % interval by resampling game days.

Variants: cutoff T-60 / T-30 / T-15 for the adjusted ratings; plus minutes lost and players out (diff home minus away);
and a "hard" version that treats P(plays) < 0.5 as out and >= 0.5 as in (recomputed from avail_listed is not needed:
approximated by the n_out features).
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from research.config import PROCESSED_DIR
from research.walkforward import SCALARS, TEST_SEASONS, prev_season, scalar_table, train_seasons
from research.walkforward_report import boot_ci, ll

C_GRID = [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]


def fit_predict(df, cols):
    out = np.full(len(df), np.nan)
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
        out[te] = best[1].predict_proba(X[te])[:, 1]
    return out


def main():
    base = scalar_table().dropna(subset=SCALARS).reset_index(drop=True)
    f = pd.read_csv(PROCESSED_DIR / "avail_features.csv.gz", dtype={"game_id": str})
    variants = {}
    for cut in (60, 30, 15):
        fc = f[f.cutoff == cut]
        d = base.merge(fc.drop(columns=["season", "g"]), on="game_id", how="left")
        ok = d.a1_home.notna()
        d.loc[ok, "p1_prev"] = (d.a1_home - d.a1_away)[ok] / 100.0
        d.loc[ok, "p3_prev"] = (d.a3_home - d.a3_away)[ok] / 5.0
        d["min_lost"] = (d.min_lost_home - d.min_lost_away).fillna(0)
        d["n_out"] = (d.n_out_home - d.n_out_away).fillna(0)
        d["has_report"] = ok.astype(float)
        variants[f"T-{cut} ratings"] = (d, SCALARS)
        variants[f"T-{cut} ratings + minutes lost, players out"] = (d, SCALARS + ["min_lost", "n_out"])
        if cut == 60:
            variants["T-60 minutes lost, players out only"] = (d.assign(p1_prev=base.p1_prev, p3_prev=base.p3_prev), SCALARS + ["min_lost", "n_out"])
    y = base.home_win.to_numpy()
    p0 = fit_predict(base, SCALARS)
    test = ~np.isnan(p0)
    l0 = ll(y[test], p0[test])
    rng = np.random.default_rng(0)
    print(f"logreg_w12 baseline pooled {l0.mean():.4f} on {test.sum()} games")
    print("| variant | pooled | gain | interval | seasons > 0 |\n|---|---|---|---|---|")
    for name, (d, cols) in variants.items():
        p = fit_predict(d, cols)
        l1 = ll(y[test], p[test])
        g = l0 - l1
        lo, hi = boot_ci(g, base.date.to_numpy()[test], rng)
        ss = base.season.to_numpy()[test]
        pos = sum(g[ss == s].mean() > 0 for s in TEST_SEASONS)
        print(f"| {name} | {l1.mean():.4f} | {g.mean():+.4f} | {lo:+.4f} to {hi:+.4f} | {pos}/5 |", flush=True)


if __name__ == "__main__":
    main()
