"""
Does a later injury report close the April gap? Logistic regression with the availability v2 columns built from the
T-60, T-30 and T-15 reports (minutes before tip-off), scored by month on the walk-forward test seasons, paired against
the same model on T-60. Also reports how often the T-15 report differs from T-60 in April versus other months.
"""
import numpy as np
import pandas as pd

from research.avail_variants import fit_predict
from research.config import PROCESSED_DIR
from research.walkforward import SCALARS, scalar_table
from research.walkforward_report import ll


def build(base, f, cut):
    d = base.merge(f[f.cutoff == cut].drop(columns=["season", "g"]), on="game_id", how="left")
    ok = d.a1_home.notna()
    d.loc[ok, "p1_prev"] = (d.a1_home - d.a1_away)[ok] / 100.0
    d.loc[ok, "p3_prev"] = (d.a3_home - d.a3_away)[ok] / 5.0
    d["min_lost"] = (d.min_lost_home - d.min_lost_away).fillna(0)
    d["n_out"] = (d.n_out_home - d.n_out_away).fillna(0)
    return d


def main():
    base = scalar_table().dropna(subset=SCALARS).reset_index(drop=True)
    f = pd.read_csv(PROCESSED_DIR / "avail_features.csv.gz", dtype={"game_id": str})
    cols = SCALARS + ["min_lost", "n_out"]
    y = base.home_win.to_numpy()
    D = {c: build(base, f, c) for c in (60, 30, 15)}
    P = {c: fit_predict(D[c], cols) for c in D}
    t = ~np.isnan(P[60])
    mon = pd.to_datetime(base.date).dt.month.to_numpy()
    changed = ((D[15].n_out != D[60].n_out) | ((D[15].min_lost - D[60].min_lost).abs() > 1)).to_numpy()
    print("| month | n | T-30 gain over T-60 | T-15 gain over T-60 (SE) | share of games where T-15 report differs |\n|---|---|---|---|---|")
    for name, m in [("all", np.ones(len(base), bool))] + [(n, mon == k) for k, n in [(10, "Oct"), (11, "Nov"), (12, "Dec"), (1, "Jan"), (2, "Feb"), (3, "Mar"), (4, "Apr")]]:
        s = t & m
        g30 = ll(y[s], P[60][s]) - ll(y[s], P[30][s])
        g15 = ll(y[s], P[60][s]) - ll(y[s], P[15][s])
        print(f"| {name} | {s.sum()} | {g30.mean():+.4f} | {g15.mean():+.4f} ({g15.std(ddof=1) / np.sqrt(s.sum()):.4f}) | {changed[s].mean():.1%} |")


if __name__ == "__main__":
    main()
