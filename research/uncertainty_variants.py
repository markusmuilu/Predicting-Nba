"""
Rating uncertainty as an input (Fable cross-sport idea 7, Glicko rating deviation). Point-in-time per team and game:
  unc = sum over the last 10 games' rotation of minute share x 1 / (1 + career minutes so far / 500)
        (rookies, returners with little data and low-minute replacements count as uncertain)
Game inputs: unc_sum = home + away; interactions unc_sum x each strength input (elo_diff, p1_prev, p3_prev), so that an
uncertain matchup can be shrunk toward 50/50. Screened on top of availability v2 (outcome and KL).
"""
import numpy as np
import pandas as pd

from research.config import PROCESSED_DIR
from research.kl_screen import boot, kl
from research.prior_ridge_lam import fit_val
from research.rotation_variants import load_logs
from research.walkforward import SCALARS, TEST_SEASONS, scalar_table
from research.walkforward_report import boot_ci, ll, market_table


def team_unc(d):
    rows = []
    career = {}
    hist = {}
    for (date, gid, team), tg in d.groupby(["GAME_DATE", "GAME_ID", "TEAM_ABBREVIATION"], sort=True):
        key = (team, gid[3:5])
        h = hist.setdefault(key, [])
        if len(h) >= 3:
            mins = {}
            for m in h[-10:]:
                for p, x in m.items():
                    mins[p] = mins.get(p, 0.0) + x
            tot = sum(mins.values())
            rows.append((gid, team, sum(x / tot / (1 + career.get(p, 0.0) / 500) for p, x in mins.items())))
        act = {p: m for p, m in zip(tg.PLAYER_ID, tg.MIN) if m > 0}
        h.append(act)
        for p, m in act.items():
            career[p] = career.get(p, 0.0) + m
    return pd.DataFrame(rows, columns=["game_id", "team", "unc"])


def main():
    tf = team_unc(load_logs())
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
    d["unc_sum"] = (d.unc_h + d.unc_a).fillna((d.unc_h + d.unc_a).mean())
    d["unc_diff"] = (d.unc_h - d.unc_a).fillna(0)
    for c in ("elo_diff", "p1_prev", "p3_prev"):
        d[f"{c}_x_unc"] = d[c] * d.unc_sum
    cols0 = SCALARS + ["min_lost", "n_out"]
    y = d.home_win.to_numpy()
    p0 = np.full(len(d), np.nan)
    for test, (_, te, p) in fit_val(d, cols0).items():
        p0[te] = p
    t = ~np.isnan(p0)
    mk = market_table()
    mm = d[["date", "home", "away"]].merge(mk[mk.market_src == "close"], on=["date", "home", "away"], how="left").p_market.to_numpy()
    cc = t & ~np.isnan(mm)
    rng = np.random.default_rng(0)
    mon = pd.to_datetime(d.date).dt.month.to_numpy()
    hi_unc = (d.unc_sum > d.unc_sum.quantile(0.8)).to_numpy()
    print("| extra | outcome gain | interval | seasons > 0 | Oct-Nov | Dec-Apr | top-20 % uncertain games | KL gain | KL interval |\n|---|---|---|---|---|---|---|---|---|")
    for name, extra in {"uncertainty x strength": ["unc_sum", "elo_diff_x_unc", "p1_prev_x_unc", "p3_prev_x_unc"], "uncertainty difference": ["unc_diff"],
                        "both": ["unc_sum", "unc_diff", "elo_diff_x_unc", "p1_prev_x_unc", "p3_prev_x_unc"]}.items():
        p = np.full(len(d), np.nan)
        for test, (_, te, pp) in fit_val(d, cols0 + extra).items():
            p[te] = pp
        gg = (ll(y, np.where(t, p0, .5)) - ll(y, np.where(t, p, .5)))[t]
        lo, hi = boot_ci(gg, d.date.to_numpy()[t], rng)
        ss = d.season.to_numpy()[t]
        pos = sum(gg[ss == s].mean() > 0 for s in TEST_SEASONS)
        gk = kl(mm[cc], p0[cc]) - kl(mm[cc], p[cc])
        a, b = boot(gk, d.date.to_numpy()[cc], rng)
        print(f"| {name} | {gg.mean():+.4f} | {lo:+.4f} to {hi:+.4f} | {pos}/5 | {gg[np.isin(mon[t], [10, 11])].mean():+.4f} | {gg[~np.isin(mon[t], [10, 11])].mean():+.4f} | {gg[hi_unc[t]].mean():+.4f} | {gk.mean():+.4f} | {a:+.4f} to {b:+.4f} |", flush=True)


if __name__ == "__main__":
    main()
