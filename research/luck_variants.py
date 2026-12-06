"""
Three-point luck (Fable review 6 Dec, item 5). Shooting variance on threes, especially opponents' three-point
percentage, is mostly noise, so ratings built on margins over- or under-rate teams that were lucky. Point-in-time per
team, season to date (earlier games only, shrunk with 10 games of zero luck):
  own_luck  = 3 x (team 3PM - team 3PA x league 3P%) per game
  opp_luck  = 3 x (opponent 3PM - opponent 3PA x league 3P%) per game   (allowed: positive = opponents shot hot)
  luck      = own_luck - opp_luck: points per game of margin explained by three-point luck
League 3P% is the season's mean so far. Game input: home minus away, / 10. Screened on top of the availability v2
logreg, outcome and KL to the close.
"""
import numpy as np
import pandas as pd

from research.avail_variants import fit_predict
from research.config import PROCESSED_DIR, RAW_DIR
from research.kl_screen import boot, kl
from research.walkforward import SCALARS, TEST_SEASONS, scalar_table
from research.walkforward_report import boot_ci, ll, market_table


def team_luck():
    t = pd.concat([pd.read_csv(f, dtype={"GAME_ID": str}, usecols=["TEAM_ABBREVIATION", "GAME_ID", "GAME_DATE", "FG3M", "FG3A"]).assign(season=f.stem.split("_")[-1])
                   for f in sorted(RAW_DIR.glob("nba_gamelog_T_20*.csv"))])
    o = t.rename(columns={"TEAM_ABBREVIATION": "opp", "FG3M": "o3m", "FG3A": "o3a"})[["GAME_ID", "opp", "o3m", "o3a"]]
    t = t.merge(o, on="GAME_ID")
    t = t[t.TEAM_ABBREVIATION != t.opp].sort_values(["GAME_DATE", "GAME_ID"])
    out = []
    for s, sg in t.groupby("season"):
        lm = la = 0.0
        acc = {}
        for date, dg in sg.groupby("GAME_DATE", sort=True):
            lp = lm / la if la > 0 else 0.355
            for r in dg.itertuples():
                a = acc.get(r.TEAM_ABBREVIATION, [0, 0, 0, 0, 0])
                n = a[4]
                own = 3 * (a[0] - a[1] * lp) / (n + 10)
                opp = 3 * (a[2] - a[3] * lp) / (n + 10)
                out.append((r.GAME_ID, r.TEAM_ABBREVIATION, own, opp))
            for r in dg.itertuples():
                a = acc.setdefault(r.TEAM_ABBREVIATION, [0, 0, 0, 0, 0])
                a[0] += r.FG3M; a[1] += r.FG3A; a[2] += r.o3m; a[3] += r.o3a; a[4] += 1
            lm += dg.FG3M.sum(); la += dg.FG3A.sum()
    return pd.DataFrame(out, columns=["game_id", "team", "own_luck", "opp_luck"])


def main():
    tf = team_luck()
    base = scalar_table().dropna(subset=SCALARS).reset_index(drop=True)
    av = pd.read_csv(PROCESSED_DIR / "avail_features.csv.gz", dtype={"game_id": str})
    d = base.merge(av[av.cutoff == 60].drop(columns=["season", "g"]), on="game_id", how="left")
    ok = d.a1_home.notna()
    d.loc[ok, "p1_prev"] = (d.a1_home - d.a1_away)[ok] / 100.0
    d.loc[ok, "p3_prev"] = (d.a3_home - d.a3_away)[ok] / 5.0
    d["min_lost"] = (d.min_lost_home - d.min_lost_away).fillna(0)
    d["n_out"] = (d.n_out_home - d.n_out_away).fillna(0)
    d = d.merge(tf.add_suffix("_h"), left_on=["game_id", "home"], right_on=["game_id_h", "team_h"], how="left")
    d = d.merge(tf.add_suffix("_a"), left_on=["game_id", "away"], right_on=["game_id_a", "team_a"], how="left")
    d["own_luck"] = ((d.own_luck_h - d.own_luck_a) / 10).fillna(0)
    d["opp_luck"] = ((d.opp_luck_h - d.opp_luck_a) / 10).fillna(0)
    d["luck"] = d.own_luck - d.opp_luck
    cols0 = SCALARS + ["min_lost", "n_out"]
    y = d.home_win.to_numpy()
    p0 = fit_predict(d, cols0)
    t = ~np.isnan(p0)
    mk = market_table()
    mm = d[["date", "home", "away"]].merge(mk[mk.market_src == "close"], on=["date", "home", "away"], how="left").p_market.to_numpy()
    c = t & ~np.isnan(mm)
    rng = np.random.default_rng(0)
    mon = pd.to_datetime(d.date).dt.month.to_numpy()
    print("| extra | outcome gain | interval | seasons > 0 | Oct-Nov | Dec-Apr | KL gain | KL interval |\n|---|---|---|---|---|---|---|---|")
    for name, extra in {"net luck": ["luck"], "own and opponent luck": ["own_luck", "opp_luck"], "opponent luck": ["opp_luck"]}.items():
        p = fit_predict(d, cols0 + extra)
        g = (ll(y, np.where(t, p0, .5)) - ll(y, np.where(t, p, .5)))[t]
        lo, hi = boot_ci(g, d.date.to_numpy()[t], rng)
        ss = d.season.to_numpy()[t]
        pos = sum(g[ss == s].mean() > 0 for s in TEST_SEASONS)
        gk = kl(mm[c], p0[c]) - kl(mm[c], p[c])
        kl_lo, kl_hi = boot(gk, d.date.to_numpy()[c], rng)
        print(f"| {name} | {g.mean():+.4f} | {lo:+.4f} to {hi:+.4f} | {pos}/5 | {g[np.isin(mon[t], [10, 11])].mean():+.4f} | {g[~np.isin(mon[t], [10, 11])].mean():+.4f} | {gk.mean():+.4f} | {kl_lo:+.4f} to {kl_hi:+.4f} |", flush=True)


if __name__ == "__main__":
    main()
