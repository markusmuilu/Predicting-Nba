"""
Roster continuity (Fable cross-sport idea 6, after TrueSkill 2's squad experience). Point-in-time per team and game,
from the minutes of the team's last 10 games:
  cont_last   share of those minutes played by players who also played for this team last season
  cont_new    share played by players who joined the team within the last 20 team games (trades, signings)
Home minus away, and the same times an October-November indicator (continuity should matter most early).
Screened on top of availability v2 (outcome and KL).
"""
import numpy as np
import pandas as pd

from research.config import PROCESSED_DIR
from research.kl_screen import boot, kl
from research.prior_ridge_lam import fit_val
from research.rotation_variants import load_logs
from research.walkforward import SCALARS, TEST_SEASONS, scalar_table
from research.walkforward_report import boot_ci, ll, market_table


def team_features(d):
    rows = []
    prev_members = {}
    for season in sorted(d.season.unique()):
        sd = d[d.season == season]
        members = {}
        hist = {}
        first_game = {}
        for (date, gid, team), tg in sd.groupby(["GAME_DATE", "GAME_ID", "TEAM_ABBREVIATION"], sort=True):
            h = hist.setdefault(team, [])
            if h:
                mins = {}
                for m in h[-10:]:
                    for p, x in m.items():
                        mins[p] = mins.get(p, 0.0) + x
                tot = sum(mins.values()) or 1.0
                last = prev_members.get(team, set())
                n = len(h)
                cl = sum(x for p, x in mins.items() if p in last) / tot
                cn = sum(x for p, x in mins.items() if n - first_game.get((team, p), 0) <= 20 and first_game.get((team, p), 0) > 0) / tot
                rows.append((gid, team, cl if last else np.nan, cn))
            act = {p: m for p, m in zip(tg.PLAYER_ID, tg.MIN) if m > 0}
            for p in act:
                first_game.setdefault((team, p), len(h))
                members.setdefault(team, set()).add(p)
            h.append(act)
        prev_members = members
    return pd.DataFrame(rows, columns=["game_id", "team", "cont_last", "cont_new"])


def main():
    tf = team_features(load_logs())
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
    early = pd.to_datetime(d.date).dt.month.isin([10, 11]).astype(float)
    for c in ("cont_last", "cont_new"):
        d[c] = (d[c + "_h"] - d[c + "_a"]).fillna(0)
        d[c + "_x_early"] = d[c] * early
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
    print("| extra | outcome gain | interval | seasons > 0 | Oct-Nov | Dec-Apr | KL gain | KL interval |\n|---|---|---|---|---|---|---|---|")
    for name, extra in {"continuity from last season": ["cont_last"], "new arrivals": ["cont_new"], "both": ["cont_last", "cont_new"],
                        "both + x Oct-Nov": ["cont_last", "cont_new", "cont_last_x_early", "cont_new_x_early"]}.items():
        p = np.full(len(d), np.nan)
        for test, (_, te, pp) in fit_val(d, cols0 + extra).items():
            p[te] = pp
        gg = (ll(y, np.where(t, p0, .5)) - ll(y, np.where(t, p, .5)))[t]
        lo, hi = boot_ci(gg, d.date.to_numpy()[t], rng)
        ss = d.season.to_numpy()[t]
        pos = sum(gg[ss == s].mean() > 0 for s in TEST_SEASONS)
        gk = kl(mm[cc], p0[cc]) - kl(mm[cc], p[cc])
        a, b = boot(gk, d.date.to_numpy()[cc], rng)
        print(f"| {name} | {gg.mean():+.4f} | {lo:+.4f} to {hi:+.4f} | {pos}/5 | {gg[np.isin(mon[t], [10, 11])].mean():+.4f} | {gg[~np.isin(mon[t], [10, 11])].mean():+.4f} | {gk.mean():+.4f} | {a:+.4f} to {b:+.4f} |", flush=True)


if __name__ == "__main__":
    main()
