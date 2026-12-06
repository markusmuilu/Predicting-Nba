"""
Recent form against the season: if tanking or coasting teams change how they play late in the season with their
listed players available, the last games' margins should show it before the ratings do. Point-in-time per team:
  form5, form10  mean point margin over the last 5 / 10 games minus the season-to-date mean margin, / 10
  plus x late (last 21 days of the season). Home minus away. Screened on top of the availability v2 logreg.
"""
import numpy as np
import pandas as pd

from research.avail_variants import fit_predict
from research.config import PROCESSED_DIR, RAW_DIR
from research.walkforward import SCALARS, TEST_SEASONS, scalar_table
from research.walkforward_report import boot_ci, ll


def team_form():
    fr = [pd.read_csv(f, dtype={"GAME_ID": str}, usecols=["TEAM_ABBREVIATION", "GAME_ID", "GAME_DATE", "PLUS_MINUS"]).assign(season=f.stem.split("_")[-1])
          for f in sorted(RAW_DIR.glob("nba_gamelog_T_20*.csv"))]
    t = pd.concat(fr).sort_values(["GAME_DATE", "GAME_ID"])
    out = []
    for (s, team), g in t.groupby(["season", "TEAM_ABBREVIATION"]):
        pm = g.PLUS_MINUS.to_numpy(float)
        cs = np.concatenate([[0], np.cumsum(pm)])
        for i, gid in enumerate(g.GAME_ID):
            if i < 10:
                out.append((gid, team, np.nan, np.nan))
                continue
            sea = cs[i] / i
            out.append((gid, team, ((cs[i] - cs[i - 5]) / 5 - sea) / 10, ((cs[i] - cs[i - 10]) / 10 - sea) / 10))
    return pd.DataFrame(out, columns=["game_id", "team", "form5", "form10"])


def main():
    tf = team_form()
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
    last = d.groupby("season").date.transform("max")
    dl = (pd.to_datetime(last) - pd.to_datetime(d.date)).dt.days
    d["late"] = (dl <= 20).astype(float)
    for c in ("form5", "form10"):
        d[c] = (d[c + "_h"] - d[c + "_a"]).fillna(0)
        d[c + "_x_late"] = d[c] * d.late
    cols0 = SCALARS + ["min_lost", "n_out"]
    y = d.home_win.to_numpy()
    p0 = fit_predict(d, cols0)
    t = ~np.isnan(p0)
    l0 = ll(y, np.where(t, p0, 0.5))
    rng = np.random.default_rng(0)
    mon = pd.to_datetime(d.date).dt.month.to_numpy()
    print("| extra | gain | interval | seasons > 0 | Dec-Apr | last 21 days |\n|---|---|---|---|---|---|")
    for name, extra in {"form10": ["form10"], "form5 + form10": ["form5", "form10"], "form x late": ["form5_x_late", "form10_x_late"],
                        "all": ["form5", "form10", "form5_x_late", "form10_x_late"]}.items():
        p = fit_predict(d, cols0 + extra)
        g = (l0 - ll(y, np.where(t, p, 0.5)))[t]
        lo, hi = boot_ci(g, d.date.to_numpy()[t], rng)
        ss = d.season.to_numpy()[t]
        pos = sum(g[ss == s].mean() > 0 for s in TEST_SEASONS)
        lt = d.late.to_numpy()[t] == 1
        print(f"| {name} | {g.mean():+.4f} | {lo:+.4f} to {hi:+.4f} | {pos}/5 | {g[~np.isin(mon[t], [10, 11])].mean():+.4f} | {g[lt].mean():+.4f} |", flush=True)


if __name__ == "__main__":
    main()
