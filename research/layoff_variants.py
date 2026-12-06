"""
Return from layoff (Fable cross-sport idea 3, after Tennis Abstract's Elo layoff adjustment), plus a gap check in the
availability features: they start from the previous game's roster, so a rotation player who missed the last game and
is no longer on the injury report (returning tonight) is not counted. Point-in-time per team and game:
  returner_val   sum of value x season minutes / 48 over top-8 players (last 20 team games) who did not play the
                 team's previous game and are not listed Out / Doubtful at T-60 (so likely back tonight)
  rusty_val      same over players in their first 3 games back after missing 5+ team games (rust, minutes limits)
  layoff_games   value-weighted mean games missed before the current return streak (capped 30)
Home minus away. Screened on top of availability v2 (outcome and KL).
"""
import numpy as np
import pandas as pd

from research.config import PROCESSED_DIR
from research.kl_screen import boot, kl
from research.prior_ridge_lam import fit_val
from research.rotation_variants import load_logs
from research.walkforward import SCALARS, TEST_SEASONS, scalar_table
from research.walkforward_report import boot_ci, ll, market_table


def team_features(d, out_set):
    rows = []
    for season, sd in d.groupby("season"):
        cum_gs, cum_min = {}, {}
        hist, tm_min = {}, {}
        streak_missed, since_return = {}, {}
        for date, dg in sd.groupby("GAME_DATE", sort=True):
            for (gid, team), tg in dg.groupby(["GAME_ID", "TEAM_ABBREVIATION"]):
                h = hist.setdefault(team, [])
                act = {p for p, m in zip(tg.PLAYER_ID, tg.MIN) if m > 0}
                if len(h) >= 5:
                    cand = {p for m in h[-20:] for p in m}
                    val = {p: cum_gs.get(p, 0.0) / (cum_min.get(p, 0.0) + 300.0) for p in cand}
                    sea = {p: tm_min.get((team, p), 0.0) / len(h) for p in cand}
                    top = sorted(cand, key=lambda p: -val[p] * sea[p])[:8]
                    ret = rusty = lay = wsum = 0.0
                    for p in top:
                        w = max(val[p], 0) * sea[p] / 48
                        if p not in h[-1] and (gid, int(p)) not in out_set:
                            ret += val[p] * sea[p] / 48
                        k = since_return.get((team, p))
                        if k is not None and k < 3 and streak_missed.get((team, p), 0) >= 5:
                            rusty += val[p] * sea[p] / 48
                        lay += w * min(streak_missed.get((team, p), 0), 30); wsum += w
                    rows.append((gid, team, ret, rusty, lay / max(wsum, 1e-6)))
                # update streaks: for rotation players of this team
                roster = {p for m in h[-20:] for p in m} | act
                for p in roster:
                    key = (team, p)
                    if p in act:
                        if key in streak_missed and since_return.get(key) is None and streak_missed[key] > 0:
                            since_return[key] = 0
                        elif since_return.get(key) is not None:
                            since_return[key] += 1
                    else:
                        if since_return.get(key) is not None:
                            since_return[key] = None; streak_missed[key] = 0
                        streak_missed[key] = streak_missed.get(key, 0) + 1
                for p in act:
                    key = (team, p)
                    if since_return.get(key) is not None and since_return[key] >= 3:
                        since_return[key] = None; streak_missed[key] = 0
                h.append(act)
                for p, m in zip(tg.PLAYER_ID, tg.MIN):
                    if m > 0:
                        tm_min[(team, p)] = tm_min.get((team, p), 0.0) + m
            for r in dg.itertuples():
                cum_gs[r.PLAYER_ID] = cum_gs.get(r.PLAYER_ID, 0.0) + r.gs
                cum_min[r.PLAYER_ID] = cum_min.get(r.PLAYER_ID, 0.0) + r.MIN
    return pd.DataFrame(rows, columns=["game_id", "team", "returner", "rusty", "layoff"])


def main():
    listed = pd.read_pickle(PROCESSED_DIR / "avail_listed.pkl")
    listed = listed[(listed.cutoff == 60) & listed.status.isin(["Out", "Doubtful"])][["game_id", "player_id"]].dropna()
    out_set = set(zip(listed.game_id.astype(str).str.zfill(10), listed.player_id.astype(int)))
    tf = team_features(load_logs(), out_set)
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
    for c in ("returner", "rusty", "layoff"):
        d[c] = (d[c + "_h"] - d[c + "_a"]).fillna(0)
    d["layoff"] /= 10
    nz = (d.returner != 0)
    print(f"games with a likely returner on either side: {nz.mean():.1%}")
    cols0 = SCALARS + ["min_lost", "n_out"]
    y = d.home_win.to_numpy()
    R0 = fit_val(d, cols0)
    p0 = np.full(len(d), np.nan)
    for test, (_, te, p) in R0.items():
        p0[te] = p
    t = ~np.isnan(p0)
    mk = market_table()
    mm = d[["date", "home", "away"]].merge(mk[mk.market_src == "close"], on=["date", "home", "away"], how="left").p_market.to_numpy()
    cc = t & ~np.isnan(mm)
    rng = np.random.default_rng(0)
    mon = pd.to_datetime(d.date).dt.month.to_numpy()
    print("| extra | outcome gain | interval | seasons > 0 | Oct-Nov | Dec-Apr | KL gain | KL interval |\n|---|---|---|---|---|---|---|---|")
    for name, extra in {"returner tonight": ["returner"], "rusty": ["rusty"], "layoff length": ["layoff"], "all three": ["returner", "rusty", "layoff"]}.items():
        p = np.full(len(d), np.nan)
        for test, (_, te, pp) in fit_val(d, cols0 + extra).items():
            p[te] = pp
        gg = (ll(y, np.where(t, p0, .5)) - ll(y, np.where(t, p, .5)))[t]
        lo, hi = boot_ci(gg, d.date.to_numpy()[t], rng)
        ss = d.season.to_numpy()[t]
        pos = sum(gg[ss == s].mean() > 0 for s in TEST_SEASONS)
        gk = kl(mm[cc], p0[cc]) - kl(mm[cc], p[cc])
        a, b = boot(gk, d.date.to_numpy()[cc], rng)
        rt = nz.to_numpy()[t]
        print(f"| {name} | {gg.mean():+.4f} | {lo:+.4f} to {hi:+.4f} | {pos}/5 | {gg[np.isin(mon[t], [10, 11])].mean():+.4f} | {gg[~np.isin(mon[t], [10, 11])].mean():+.4f} | {gk.mean():+.4f} | {a:+.4f} to {b:+.4f} | returner games {gg[rt].mean():+.4f} |", flush=True)


if __name__ == "__main__":
    main()
