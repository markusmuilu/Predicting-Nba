"""
Previous-season RAPM (regularised adjusted plus-minus) from pbpstats season lineup totals (research/pbp_lineups_fetch.py)
as a player value, and a screen of the team strength built from it on top of the availability v2 logreg.

RAPM per season: each lineup row gives two observations, offence (points per 100 own possessions) and defence (points
allowed per 100 possessions), weighted by possessions; offence = c + sum of the five players' o_i, defence = c - sum d_i.
Ridge (lambda 3000 possessions-weighted) so rarely seen players shrink to 0. Player value for season s:
0.7 x RAPM(s-1) + 0.3 x RAPM(s-2), 0 when unseen (rookies).
Team strength at a game: sum over players who played for the team in its last 10 games (point-in-time, from the logs)
of value x minutes share x 5, dropping players listed Out at T-60. Game input rapm_diff = home minus away (per 100
possessions / 10). Screened on top of the availability v2 logreg; also a version replacing p3_prev.
"""
import json

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import Ridge

from research.avail_variants import fit_predict
from research.config import PROCESSED_DIR, RAW_DIR
from research.walkforward import SCALARS, TEST_SEASONS, scalar_table
from research.walkforward_report import boot_ci, ll

LAM = 3000.0


def season_rapm(season):
    rows = []
    for f in sorted((RAW_DIR / "pbp_lineups").glob(f"{season}_*.json")):
        rows += json.loads(f.read_text())
    if not rows:
        return None
    df = pd.DataFrame(rows).dropna(subset=["EntityId"])
    players = sorted({p for e in df.EntityId for p in e.split("-")})
    ix = {p: i for i, p in enumerate(players)}
    n, P = len(df), len(players)
    r, c = [], []
    for k, e in enumerate(df.EntityId):
        for p in e.split("-"):
            r.append(k); c.append(ix[p])
    A = sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(n, P))
    Z = sp.csr_matrix((n, P))
    X = sp.vstack([sp.hstack([A, Z]), sp.hstack([Z, -A])]).tocsr()
    op, dp = df.OffPoss.fillna(0).to_numpy(float), df.DefPoss.fillna(0).to_numpy(float)
    y = np.concatenate([100 * df.Points.fillna(0) / np.maximum(op, 1), 100 * df.OpponentPoints.fillna(0) / np.maximum(dp, 1)])
    w = np.concatenate([op, dp])
    keep = w > 0
    m = Ridge(alpha=LAM, fit_intercept=True).fit(X[keep], y[keep], sample_weight=w[keep])
    o, d = m.coef_[:P], m.coef_[P:]
    return pd.Series(o + d, index=[int(p) for p in players])


def main():
    seasons = sorted({f.name.split("_")[0] for f in (RAW_DIR / "pbp_lineups").glob("*.json")})
    R = {s: season_rapm(s) for s in seasons}
    for s in seasons:
        v = R[s]
        print(s, len(v), "top:", v.sort_values().tail(3).round(1).to_dict())
    def value(season):
        y = int(season[:4])
        p1, p2 = f"{y - 1}-{str(y)[2:]}", f"{y - 2}-{str(y - 1)[2:]}"
        a = R.get(p1, pd.Series(dtype=float)); b = R.get(p2, pd.Series(dtype=float))
        if a is None or len(a) == 0:
            return None
        idx = a.index.union(b.index)
        return 0.7 * a.reindex(idx).fillna(0) + 0.3 * b.reindex(idx).fillna(0)

    listed = pd.read_pickle(PROCESSED_DIR / "avail_listed.pkl")
    listed = listed[(listed.cutoff == 60) & (listed.status == "Out")][["game_id", "player_id"]].dropna()
    out_set = set(zip(listed.game_id.astype(str).str.zfill(10), listed.player_id.astype(int)))
    rows = []
    for f in sorted(RAW_DIR.glob("nba_gamelog_P_20*.csv")):
        season = f.stem.split("_")[-1]
        val = value(season)
        if val is None:
            continue
        d = pd.read_csv(f, dtype={"GAME_ID": str}, usecols=["PLAYER_ID", "TEAM_ABBREVIATION", "GAME_ID", "GAME_DATE", "MIN"]).sort_values(["GAME_DATE", "GAME_ID"])
        d["MIN"] = d.MIN.fillna(0).astype(float)
        for team, tg in d.groupby("TEAM_ABBREVIATION"):
            games = list(tg.groupby("GAME_ID", sort=False))
            games.sort(key=lambda x: x[1].GAME_DATE.iloc[0])
            hist = []
            for gid, g in games:
                if hist:
                    mins = {}
                    for m in hist[-10:]:
                        for p, x in m.items():
                            mins[p] = mins.get(p, 0.0) + x
                    mins = {p: x for p, x in mins.items() if (gid, p) not in out_set}
                    tot = sum(mins.values())
                    if tot > 0:
                        rows.append((gid, team, sum(5 * x / tot * val.get(p, 0.0) for p, x in mins.items())))
                hist.append(dict(zip(g.PLAYER_ID, g.MIN)))
    tf = pd.DataFrame(rows, columns=["game_id", "team", "rapm"])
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
    d["rapm_diff"] = (d.rapm_h - d.rapm_a) / 10
    have = d.rapm_diff.notna()
    print(f"games with RAPM: {have.sum()} of {len(d)}; seasons {sorted(d.season[have].unique())}")
    d = d[have].reset_index(drop=True)
    cols0 = SCALARS + ["min_lost", "n_out"]
    y = d.home_win.to_numpy()
    p0 = fit_predict(d, cols0)
    t = ~np.isnan(p0)
    l0 = ll(y, np.where(t, p0, 0.5))
    mon = pd.to_datetime(d.date).dt.month.to_numpy()
    rng = np.random.default_rng(0)
    print("| variant | gain | interval | seasons > 0 | Oct-Nov | Dec-Apr |\n|---|---|---|---|---|---|")
    no_p3 = [c for c in cols0 if c != "p3_prev"]
    for name, cols in {"+ RAPM": cols0 + ["rapm_diff"], "RAPM instead of ridge plus-minus": no_p3 + ["rapm_diff"]}.items():
        p = fit_predict(d, cols)
        g = (l0 - ll(y, np.where(t, p, 0.5)))[t]
        lo, hi = boot_ci(g, d.date.to_numpy()[t], rng)
        ss, mm = d.season.to_numpy()[t], mon[t]
        pos = sum(g[ss == s].mean() > 0 for s in TEST_SEASONS)
        print(f"| {name} | {g.mean():+.4f} | {lo:+.4f} to {hi:+.4f} | {pos}/5 | {g[np.isin(mm, [10, 11])].mean():+.4f} | {g[~np.isin(mm, [10, 11])].mean():+.4f} |", flush=True)


if __name__ == "__main__":
    main()
