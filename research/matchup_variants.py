"""
Matchup data as a pre-game input (career-session suggestion: one cheap test, drop below 0.002).
Point-in-time, per season, cumulating over earlier game days only (data 2017-18 on):
  off_ppp_i   offensive player's points per partial possession so far, shrunk to the league rate with 150 possessions
  resid       per pair: points scored minus off_ppp_i * possessions (points allowed above what that scorer usually gets)
  def_i       defender's cumulative resid / (cumulative possessions + 300), with last season's final value as the prior
              (weight 300 possessions), so a negative value is a good defender adjusted for whom he guarded
  team def    possession-weighted mean def_i of the defenders the team used in its last 10 games, with today's def_i
  team off    same for offence: off_i = (pts - expected from defenders' def_i) not used; instead off rate relative to league
Game inputs: def_diff = team def home minus away (scaled per 100 possessions), off_diff likewise. Screened on top of the
availability v2 logreg (T-60) for 2018-19 onward test seasons (all five test seasons have data).
"""
import numpy as np
import pandas as pd

from research.avail_variants import fit_predict
from research.config import PROCESSED_DIR
from research.walkforward import SCALARS, TEST_SEASONS, scalar_table
from research.walkforward_report import boot_ci, ll


def features(pairs, games):
    gd = games.set_index("game_id").date
    pairs = pairs[pairs.game_id.isin(gd.index)].copy()
    pairs["date"] = pairs.game_id.map(gd)
    out = []
    prior_def, prior_off = {}, {}
    for season in sorted(pairs.season.unique()):
        sp = pairs[pairs.season == season].sort_values("date")
        lg_ppp = sp.pts.sum() / max(sp.poss.sum(), 1)
        o_pts, o_poss, d_res, d_poss = {}, {}, {}, {}
        recent = {}   # team -> list of dicts defender->poss (as defending team), offender->poss
        for date, dp in sp.groupby("date", sort=True):
            def dval(p):
                return (d_res.get(p, 0.0) + 300 * prior_def.get(p, 0.0)) / (d_poss.get(p, 0.0) + 300)
            def oval(p):
                return (o_pts.get(p, 0.0) + 150 * (lg_ppp + prior_off.get(p, 0.0))) / (o_poss.get(p, 0.0) + 150) - lg_ppp
            for gid, gp in dp.groupby("game_id"):
                teams = gp.team.unique()
                for off_team in teams:
                    def_team = [t for t in teams if t != off_team]
                    if not def_team:
                        continue
                    for team, role in ((off_team, "off"), (def_team[0], "def")):
                        h = recent.get((team, role), [])[-10:]
                        if len(h) >= 3:
                            w = {}
                            for m in h:
                                for p, v in m.items():
                                    w[p] = w.get(p, 0.0) + v
                            tot = sum(w.values())
                            val = sum(v * (dval(p) if role == "def" else oval(p)) for p, v in w.items()) / tot
                            out.append((gid, team, role, val))
            for gid, gp in dp.groupby("game_id"):
                exp = gp.player.map(lambda p: lg_ppp + oval(p)).to_numpy() * gp.poss.to_numpy()
                res = gp.pts.to_numpy() - exp
                teams = gp.team.unique()
                for r, e in zip(gp.itertuples(), res):
                    o_pts[r.player] = o_pts.get(r.player, 0.0) + r.pts
                    o_poss[r.player] = o_poss.get(r.player, 0.0) + r.poss
                    d_res[r.opp] = d_res.get(r.opp, 0.0) + e
                    d_poss[r.opp] = d_poss.get(r.opp, 0.0) + r.poss
                for t in teams:
                    off = gp[gp.team == t].groupby("player").poss.sum().to_dict()
                    dfn = gp[gp.team == t].groupby("opp").poss.sum().to_dict()
                    other = [x for x in teams if x != t]
                    recent.setdefault((t, "off"), []).append(off)
                    if other:
                        recent.setdefault((other[0], "def"), []).append(dfn)
        prior_def = {p: 0.5 * d_res[p] / (d_poss[p] + 300) for p in d_poss}
        prior_off = {p: 0.5 * ((o_pts[p] + 150 * lg_ppp) / (o_poss[p] + 150) - lg_ppp) for p in o_poss}
    f = pd.DataFrame(out, columns=["game_id", "team", "role", "val"]).drop_duplicates(["game_id", "team", "role"])
    return f.pivot_table(index=["game_id", "team"], columns="role", values="val").reset_index()


def main():
    pairs = pd.read_csv(PROCESSED_DIR / "matchups_pairs.csv.gz", dtype={"game_id": str})
    games = pd.read_csv(PROCESSED_DIR / "dl_games.csv", dtype={"game_id": str})
    tf = features(pairs, games)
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
    d["def_diff"] = ((d.def_h - d.def_a) * 100).fillna(0)
    d["off_diff"] = ((d.off_h - d.off_a) * 100).fillna(0)
    d["net_diff"] = d.off_diff - d.def_diff
    cov = d.def_h.notna() & d.def_a.notna()
    print(f"coverage in test seasons: {cov[d.season.isin(TEST_SEASONS)].mean():.1%}")
    cols0 = SCALARS + ["min_lost", "n_out"]
    y = d.home_win.to_numpy()
    p0 = fit_predict(d, cols0)
    t = ~np.isnan(p0)
    l0 = ll(y, np.where(t, p0, 0.5))
    mon = pd.to_datetime(d.date).dt.month.to_numpy()
    rng = np.random.default_rng(0)
    print("| extra | gain | interval | seasons > 0 | Oct-Nov | Dec-Apr | Apr |\n|---|---|---|---|---|---|---|")
    for name, extra in {"matchup defence": ["def_diff"], "matchup offence": ["off_diff"], "both": ["def_diff", "off_diff"], "net only": ["net_diff"]}.items():
        p = fit_predict(d, cols0 + extra)
        g = (l0 - ll(y, np.where(t, p, 0.5)))[t]
        lo, hi = boot_ci(g, d.date.to_numpy()[t], rng)
        ss, mm = d.season.to_numpy()[t], mon[t]
        pos = sum(g[ss == s].mean() > 0 for s in TEST_SEASONS)
        print(f"| {name} | {g.mean():+.4f} | {lo:+.4f} to {hi:+.4f} | {pos}/5 | {g[np.isin(mm, [10, 11])].mean():+.4f} | {g[~np.isin(mm, [10, 11])].mean():+.4f} | {g[mm == 4].mean():+.4f} |", flush=True)


if __name__ == "__main__":
    main()
