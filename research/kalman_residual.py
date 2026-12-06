"""
Kalman-filtered team residual on top of the player sum (Fable cross-sport idea 1, after Glickman and Stern's
state-space model). Each team has a latent strength s that the player ratings miss (scheme, chemistry, coaching):
  actual home margin = lineup margin (ridge plus-minus with the players who played, pre-game betas: p3_act x 5)
                       + s_home - s_away + noise (variance R = 13^2)
s follows a random walk with variance q per game; at a season start s is multiplied by 0.5 and its variance grows by
q0. Filter updates only after each game, so the pre-game state is point-in-time. Inputs: kal = (s_home - s_away) / 10
and kal_var = the summed state variance. q chosen per fold on the validation season. Screened on top of availability v2.
"""
import numpy as np
import pandas as pd

from research.config import PROCESSED_DIR, RAW_DIR
from research.kl_screen import boot, kl
from research.prior_ridge_lam import fit_val
from research.walkforward import SCALARS, TEST_SEASONS, scalar_table
from research.walkforward_report import boot_ci, ll, market_table

R = 13.0 ** 2
import os
CARRY = float(os.environ.get("KAL_CARRY", "0.5"))


def filt(g, q, q0=4.0, carry=CARRY):
    s, P = {}, {}
    out = np.zeros((len(g), 2))
    season = None
    for i, r in enumerate(g.itertuples(index=False)):
        if r.season != season:
            for k in s:
                s[k] *= carry; P[k] += q0
            season = r.season
        sh, sa = s.get(r.home, 0.0), s.get(r.away, 0.0)
        ph, pa = P.get(r.home, 9.0), P.get(r.away, 9.0)
        out[i] = (sh - sa, ph + pa)
        if np.isnan(r.resid):
            continue
        v = r.resid - (sh - sa)
        S = ph + pa + R
        s[r.home] = sh + ph / S * v
        s[r.away] = sa - pa / S * v
        P[r.home] = ph - ph * ph / S + q
        P[r.away] = pa - pa * pa / S + q
    return out


def main():
    g = pd.read_csv(PROCESSED_DIR / "player_ratings.csv", dtype={"game_id": str}).sort_values(["date", "game_id"]).reset_index(drop=True)
    t = pd.concat([pd.read_csv(f, dtype={"GAME_ID": str}, usecols=["GAME_ID", "TEAM_ABBREVIATION", "PTS"]) for f in sorted(RAW_DIR.glob("nba_gamelog_T_20*.csv"))])
    g = g.merge(t.rename(columns={"GAME_ID": "game_id", "TEAM_ABBREVIATION": "home", "PTS": "ph"}), on=["game_id", "home"], how="left")
    g = g.merge(t.rename(columns={"GAME_ID": "game_id", "TEAM_ABBREVIATION": "away", "PTS": "pa"}), on=["game_id", "away"], how="left")
    g["resid"] = (g.ph - g.pa) - g.p3_act
    okm = g.resid.notna()
    print(f"lineup margin vs actual: corr {g.p3_act[okm].astype(float).corr((g.ph - g.pa)[okm].astype(float)):.3f}; resid sd {g.resid.std():.1f}; mean {g.resid.mean():.2f}")
    feats = {}
    for q in (0.05, 0.2, 0.5, 1.5):
        f = filt(g, q)
        feats[q] = pd.DataFrame({"game_id": g.game_id, f"kal_{q}": f[:, 0] / 10, f"kv_{q}": f[:, 1] / 100})
    base = scalar_table().dropna(subset=SCALARS).reset_index(drop=True)
    av = pd.read_csv(PROCESSED_DIR / "avail_features.csv.gz", dtype={"game_id": str})
    d = base.merge(av[av.cutoff == 60].drop(columns=["season", "g"]), on="game_id", how="left")
    ok = d.a1_home.notna()
    d.loc[ok, "p1_prev"] = (d.a1_home - d.a1_away)[ok] / 100.0
    d.loc[ok, "p3_prev"] = (d.a3_home - d.a3_away)[ok] / 5.0
    d["min_lost"] = (d.min_lost_home - d.min_lost_away).fillna(0)
    d["n_out"] = (d.n_out_home - d.n_out_away).fillna(0)
    for q, f in feats.items():
        d = d.merge(f, on="game_id", how="left")
    cols0 = SCALARS + ["min_lost", "n_out"]
    y = d.home_win.to_numpy()
    R0 = fit_val(d, cols0)
    p0 = np.full(len(d), np.nan)
    for test, (_, te, p) in R0.items():
        p0[te] = p
    Rq = {q: fit_val(d, cols0 + [f"kal_{q}"]) for q in feats}
    Rqv = {q: fit_val(d, cols0 + [f"kal_{q}", f"kv_{q}"]) for q in feats}
    t = ~np.isnan(p0)
    mk = market_table()
    mm = d[["date", "home", "away"]].merge(mk[mk.market_src == "close"], on=["date", "home", "away"], how="left").p_market.to_numpy()
    cc = t & ~np.isnan(mm)
    rng = np.random.default_rng(0)
    mon = pd.to_datetime(d.date).dt.month.to_numpy()
    rows = {}
    for q in feats:
        for lab, RR in ((f"kal q={q}", Rq), (f"kal + var q={q}", Rqv)):
            p = np.full(len(d), np.nan)
            for test, (_, te, pp) in RR[q].items():
                p[te] = pp
            rows[lab] = p
    pf = np.full(len(d), np.nan)
    ch = {}
    for test in TEST_SEASONS:
        q = min(feats, key=lambda q: Rq[q][test][0])
        ch[test] = q
        pf[Rq[q][test][1]] = Rq[q][test][2]
    rows["kal, q chosen per fold on validation"] = pf
    print("chosen:", ch)
    print("| variant | outcome gain | interval | seasons > 0 | Oct-Nov | Dec-Apr | KL gain | KL interval |\n|---|---|---|---|---|---|---|---|")
    for name, p in rows.items():
        gg = (ll(y, np.where(t, p0, .5)) - ll(y, np.where(t, p, .5)))[t]
        lo, hi = boot_ci(gg, d.date.to_numpy()[t], rng)
        ss = d.season.to_numpy()[t]
        pos = sum(gg[ss == s].mean() > 0 for s in TEST_SEASONS)
        gk = kl(mm[cc], p0[cc]) - kl(mm[cc], p[cc])
        a, b = boot(gk, d.date.to_numpy()[cc], rng)
        print(f"| {name} | {gg.mean():+.4f} | {lo:+.4f} to {hi:+.4f} | {pos}/5 | {gg[np.isin(mon[t], [10, 11])].mean():+.4f} | {gg[~np.isin(mon[t], [10, 11])].mean():+.4f} | {gk.mean():+.4f} | {a:+.4f} to {b:+.4f} |", flush=True)


if __name__ == "__main__":
    main()
