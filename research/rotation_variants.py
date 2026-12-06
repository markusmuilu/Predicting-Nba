"""
Rotation features (career-session suggestion 6 Dec): does recent playing time, rather than the season average, carry the
late-season signal (stars rested or limited, young players given minutes) that the injury report misses?

Point-in-time per team and game, from the player game logs of earlier games only:
  value_i      season-to-date game score per minute of player i, shrunk: sum(GmSc) / (minutes + 300)
  season_str   sum_i value_i * (player's average minutes over his games for this team so far)
  recent_str   sum_i value_i * (average minutes over the team's last 5 games, 0 when he did not play)
  rot_shift    (recent_str - season_str) / 48       how much stronger or weaker the recent rotation is
  top3_shift   share of minutes of the team's 3 best players (by value) in the last 5 games minus their season share
Game inputs: home minus away. Screened on top of the availability v2 logreg (T-60), gain by month.
Diagnostic (uses the game itself, not a feature): minutes surprise of the 7 best players, actual minus season average,
and the best model's April gap split by it.
"""
import numpy as np
import pandas as pd

from research.avail_variants import fit_predict
from research.config import PROCESSED_DIR, RAW_DIR
from research.walkforward import SCALARS, TEST_SEASONS, scalar_table
from research.walkforward_report import boot_ci, ll


def load_logs():
    fr = []
    for f in sorted(RAW_DIR.glob("nba_gamelog_P_20*.csv")):
        d = pd.read_csv(f, dtype={"GAME_ID": str}, usecols=["PLAYER_ID", "TEAM_ABBREVIATION", "GAME_ID", "GAME_DATE", "MIN", "PTS", "FGM", "FGA", "FTM", "FTA", "OREB", "DREB", "AST", "STL", "BLK", "PF", "TOV"])
        d["season"] = f.stem.split("_")[-1]
        fr.append(d)
    d = pd.concat(fr)
    d["gs"] = d.PTS + 0.4 * d.FGM - 0.7 * d.FGA - 0.4 * (d.FTA - d.FTM) + 0.7 * d.OREB + 0.3 * d.DREB + d.STL + 0.7 * d.AST + 0.7 * d.BLK - 0.4 * d.PF - d.TOV
    d["MIN"] = d.MIN.fillna(0).astype(float)
    return d.sort_values(["GAME_DATE", "GAME_ID"])


def team_features(d):
    rows = []
    for season, sd in d.groupby("season"):
        cum_gs, cum_min = {}, {}
        dates = sorted(sd.GAME_DATE.unique())
        by_team = {t: [] for t in sd.TEAM_ABBREVIATION.unique()}   # list of (game_id, {pid: min})
        tm_min, tm_n = {}, {}                                       # per (team, pid): minutes and games for this team
        for date in dates:
            dg = sd[sd.GAME_DATE == date]
            for (gid, team), tg in dg.groupby(["GAME_ID", "TEAM_ABBREVIATION"]):
                hist = by_team[team]
                cand = {p for _, m in hist[-10:] for p in m}
                if len(hist) >= 5 and cand:
                    val = {p: cum_gs.get(p, 0.0) / (cum_min.get(p, 0.0) + 300.0) for p in cand}
                    last5 = hist[-5:]
                    rec = {p: np.mean([m.get(p, 0.0) for _, m in last5]) for p in cand}
                    sea = {p: tm_min[(team, p)] / max(tm_n[(team, p)], 1) for p in cand}
                    season_str = sum(val[p] * sea[p] for p in cand)
                    recent_str = sum(val[p] * rec[p] for p in cand)
                    top3 = sorted(cand, key=lambda p: -val[p] * sea[p])[:3]
                    tot_games = len(hist)
                    sea_share = sum(tm_min[(team, p)] for p in top3) / (240.0 * tot_games)
                    rec_share = sum(rec[p] for p in top3) / 240.0
                    top7 = sorted(cand, key=lambda p: -val[p] * sea[p])[:7]
                    act = dict(zip(tg.PLAYER_ID, tg.MIN))
                    surprise = sum(act.get(p, 0.0) - sea[p] for p in top7)
                    rows.append((gid, team, (recent_str - season_str) / 48.0, rec_share - sea_share, surprise))
                mins = dict(zip(tg.PLAYER_ID, tg.MIN))
                hist.append((gid, {p: m for p, m in mins.items() if m > 0}))
                for p, m in mins.items():
                    if m > 0:
                        tm_min[(team, p)] = tm_min.get((team, p), 0.0) + m
                        tm_n[(team, p)] = tm_n.get((team, p), 0) + 1
            for r in dg.itertuples():
                cum_gs[r.PLAYER_ID] = cum_gs.get(r.PLAYER_ID, 0.0) + r.gs
                cum_min[r.PLAYER_ID] = cum_min.get(r.PLAYER_ID, 0.0) + r.MIN
    return pd.DataFrame(rows, columns=["game_id", "team", "rot_shift", "top3_shift", "surprise"])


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
    h = tf.rename(columns=lambda c: c if c == "game_id" else c + "_h")
    a = tf.rename(columns=lambda c: c if c == "game_id" else c + "_a")
    d = d.merge(h, left_on=["game_id", "home"], right_on=["game_id", "team_h"], how="left").merge(a, left_on=["game_id", "away"], right_on=["game_id", "team_a"], how="left")
    for c in ("rot_shift", "top3_shift", "surprise"):
        d[c] = (d[c + "_h"] - d[c + "_a"]).fillna(0)
    d["late"] = pd.to_datetime(d.date).dt.month.isin([3, 4]).astype(float)
    d["rot_shift_x_late"] = d.rot_shift * d.late
    d["top3_shift_x_late"] = d.top3_shift * d.late
    d.to_csv(PROCESSED_DIR / "rotation_features.csv.gz", index=False, columns=["game_id", "rot_shift", "top3_shift", "surprise"])
    cols0 = SCALARS + ["min_lost", "n_out"]
    y = d.home_win.to_numpy()
    p0 = fit_predict(d, cols0)
    t = ~np.isnan(p0)
    l0 = ll(y, np.where(t, p0, 0.5))
    mon = pd.to_datetime(d.date).dt.month.to_numpy()
    rng = np.random.default_rng(0)
    print(f"baseline pooled {l0[t].mean():.4f}")
    print("| extra | gain | interval | seasons > 0 | Dec-Apr | Mar-Apr | Apr |\n|---|---|---|---|---|---|---|")
    for name, extra in {"rotation shift": ["rot_shift"], "top-3 minutes shift": ["top3_shift"], "both": ["rot_shift", "top3_shift"],
                        "both + late interactions": ["rot_shift", "top3_shift", "rot_shift_x_late", "top3_shift_x_late"]}.items():
        p = fit_predict(d, cols0 + extra)
        g = (l0 - ll(y, np.where(t, p, 0.5)))[t]
        lo, hi = boot_ci(g, d.date.to_numpy()[t], rng)
        ss, mm = d.season.to_numpy()[t], mon[t]
        pos = sum(g[ss == s].mean() > 0 for s in TEST_SEASONS)
        print(f"| {name} | {g.mean():+.4f} | {lo:+.4f} to {hi:+.4f} | {pos}/5 | {g[~np.isin(mm, [10, 11])].mean():+.4f} | {g[np.isin(mm, [3, 4])].mean():+.4f} | {g[mm == 4].mean():+.4f} |", flush=True)


if __name__ == "__main__":
    main()
