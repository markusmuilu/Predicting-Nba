"""
Player value with an informative prior (Fable review 6 Dec, item 2). The ridge plus-minus (P3) shrinks every player to
0, so a newcomer or a bench player who suddenly starts is rated as league average, and "minutes lost" has to do the
ratings' job. Here the ridge shrinks each player towards a box-score prior instead:
  solve (A + lam I) beta = b + lam mu,   mu_i = shrink(SPM_i)
SPM (statistical plus-minus) = linear map from a player's per-36 box score to his ridge coefficient, fitted ONCE on the
pure ridge snapshot at the end of 2016-17 (players with 1,500+ minutes 2012-17), so no validation or test season is
used. Box stats are cumulated with a 0.7 carry at each season boundary; mu = m/(m+500) SPM + 500/(m+500) repl, repl the
minutes-weighted mean coefficient of low-minute players. Same online scheme as P3 (lam 10, half-life 1000, refit
every 10 games). Team value: previous-game roster minus players Out on the T-60 report, expected-minute weights.
Screened on top of the availability v2 logreg (outcome and KL to the close).
"""
import numpy as np
import pandas as pd

from research.avail_variants import fit_predict
from research.config import PROCESSED_DIR
from research.fetch import nba_game_log
from research.kl_screen import kl, boot
from research.player_ratings import MinutesTracker, prepare, usable_seasons, weights
from research.walkforward import SCALARS, TEST_SEASONS, scalar_table
from research.walkforward_report import boot_ci, ll, market_table

STATS = ["PTS", "FGA", "FTA", "FG3M", "OREB", "DREB", "AST", "STL", "BLK", "TOV", "PF"]


def box_arrays(seasons, index):
    plog = pd.concat([nba_game_log(s, "P") for s in seasons], ignore_index=True)
    plog["MIN"] = plog["MIN"].fillna(0)
    plog = plog[plog["MIN"] > 0]
    out = {}
    for (gid, team), grp in plog.groupby(["GAME_ID", "TEAM_ABBREVIATION"]):
        out[(gid, team)] = grp[STATS].fillna(0).to_numpy(float)
    return out


def run(games, rosters, box, n, coef, icpt, repl, out_set, lam=10.0, half_life=1000.0, refit_every=10, M0=500.0, snapshots=None, act=None, rolling=None):
    tracker = MinutesTracker(n)
    A = np.zeros((n + 1, n + 1)); b = np.zeros(n + 1); beta = np.zeros(n + 1)
    S = np.zeros((n, len(STATS))); M = np.zeros(n)
    gamma = 0.5 ** (1.0 / half_life)
    last_roster, last_active = {}, np.full(n, -10**9)
    pred = np.zeros(len(games)); batch = []
    season_prev = None

    def mu_of(idx):
        m = M[idx]
        spm = icpt + (S[idx] / np.maximum(m, 1)[:, None] * 36.0) @ coef
        w = m / (m + M0)
        return w * spm + (1 - w) * repl

    def solve(i):
        active = np.where(last_active > i - 3000)[0]
        idx = np.concatenate([[0], active + 1])
        Asub = A[np.ix_(idx, idx)] + lam * np.eye(len(idx))
        Asub[0, 0] -= lam - 1e-3
        rhs = b[idx].copy()
        rhs[1:] += lam * mu_of(active)
        sol = np.linalg.solve(Asub, rhs)
        beta[:] = 0.0
        beta[idx] = sol

    for i, g in enumerate(games.itertuples(index=False)):
        if g.season != season_prev:
            S *= 0.7; M *= 0.7; season_prev = g.season
            if rolling is not None and g.season in rolling:      # SPM refitted on data before this season only
                coef, icpt, repl = rolling[g.season]
        ids_h, min_h = rosters[(g.game_id, g.home)]
        ids_a, min_a = rosters[(g.game_id, g.away)]
        if snapshots is not None:
            snapshots.append(beta[1:].astype(np.float32).copy())
        if act is not None:
            act[i] = beta[0] + (weights(ids_h, tracker) * beta[ids_h + 1]).sum() - (weights(ids_a, tracker) * beta[ids_a + 1]).sum()
        ph, pa = last_roster.get(g.home), last_roster.get(g.away)
        if ph is not None and pa is not None:
            def val(ids):
                keep = np.array([(g.game_id, int(pid_of[k])) not in out_set for k in ids])
                ids = ids[keep] if keep.sum() >= 5 else ids
                bb = np.where(last_active[ids] > -10**9, beta[ids + 1], mu_of(ids))
                return (weights(ids, tracker) * bb).sum()
            pred[i] = beta[0] + val(ph) - val(pa)
        else:
            pred[i] = np.nan
        cols = np.concatenate([[0], ids_h + 1, ids_a + 1])
        vals = np.concatenate([[1.0], min_h / 48.0, -(min_a / 48.0)])
        batch.append((cols, vals, g.PTS_home - g.PTS_away))
        tracker.update(ids_h, min_h); tracker.update(ids_a, min_a)
        for ids, mins, key in ((ids_h, min_h, g.home), (ids_a, min_a, g.away)):
            if (g.game_id, key) in box:     # today's unplayed games in the shadow model have no box score
                S[ids] += box[(g.game_id, key)]; M[ids] += mins
        last_roster[g.home], last_roster[g.away] = ids_h, ids_a
        last_active[ids_h] = i; last_active[ids_a] = i
        if (i + 1) % refit_every == 0:
            A *= gamma ** refit_every; b *= gamma ** refit_every
            for age, (c, v, y) in enumerate(reversed(batch)):
                w = gamma ** age
                A[np.ix_(c, c)] += w * np.outer(v, v); b[c] += w * y * v
            batch = []
            solve(i)
    return pred


pid_of = None


def rolling_spm(games, plog, S3, first_fit="2017-18", years=4):
    """Per season from first_fit on: SPM fitted on the pure ridge snapshot at that season's first game, against
    players' box rates over the previous `years` seasons (1,500+ minutes). Point-in-time: only earlier seasons."""
    from sklearn.linear_model import Ridge as R
    idx = {p: k for k, p in enumerate(pid_of)}
    yr = plog.SEASON_ID.astype(str).str[-4:].astype(int)
    out = {}
    for season in sorted(games.season.unique()):
        if season < first_fit:
            continue
        y0 = int(season[:4])
        first = int(np.where(games.season == season)[0].min())
        beta = np.asarray(S3[first])
        w = plog[(yr < y0) & (yr >= y0 - years)]
        agg = w.groupby("PLAYER_ID")[STATS + ["MIN"]].sum()
        big = agg[agg.MIN >= 1500]
        X = big[STATS].to_numpy() / big.MIN.to_numpy()[:, None] * 36
        m = R(alpha=1.0).fit(X, beta[[idx[p] for p in big.index]], sample_weight=big.MIN.to_numpy())
        low = agg.MIN[(agg.MIN > 100) & (agg.MIN < 1500)]
        repl = float(np.average(beta[[idx[p] for p in low.index]], weights=low.to_numpy()))
        out[season] = (m.coef_, m.intercept_, repl)
    return out


def main():
    global pid_of
    seasons = usable_seasons()
    games, rosters, n = prepare(seasons)
    plog = pd.concat([nba_game_log(s, "P") for s in seasons], ignore_index=True)
    plog = plog[plog["MIN"].fillna(0) > 0]
    pid_of = np.array(list(dict.fromkeys(plog["PLAYER_ID"])))
    box = box_arrays(seasons, None)
    # SPM fitted on the pure ridge snapshot at the end of 2016-17
    S3 = np.load(PROCESSED_DIR / "snap_p3.npy", mmap_mode="r")
    last17 = int(np.where(games.season == "2016-17")[0].max())
    beta17 = np.asarray(S3[last17 + 1])
    early = plog[plog.SEASON_ID.astype(str).str[-4:].astype(int) <= 2016]
    agg = early.groupby("PLAYER_ID")[STATS + ["MIN"]].sum()
    idx = {p: k for k, p in enumerate(pid_of)}
    agg = agg[agg.MIN >= 1500]
    X = agg[STATS].to_numpy() / agg.MIN.to_numpy()[:, None] * 36
    y = beta17[[idx[p] for p in agg.index]]
    from sklearn.linear_model import Ridge as R
    spm = R(alpha=1.0).fit(X, y, sample_weight=agg.MIN.to_numpy())
    low = early.groupby("PLAYER_ID").MIN.sum()
    low = low[(low > 100) & (low < 1500)]
    repl = float(np.average(beta17[[idx[p] for p in low.index]], weights=low.to_numpy()))
    print("SPM coef per 36:", dict(zip(STATS, spm.coef_.round(3))), "icpt", round(spm.intercept_, 2), "repl", round(repl, 2), "R2", round(spm.score(X, y, sample_weight=agg.MIN.to_numpy()), 3))
    listed = pd.read_pickle(PROCESSED_DIR / "avail_listed.pkl")
    listed = listed[(listed.cutoff == 60) & (listed.status == "Out")][["game_id", "player_id"]].dropna()
    out_set = set(zip(listed.game_id.astype(str).str.zfill(10), listed.player_id.astype(int)))
    res = {}
    for lam in (10.0, 30.0):
        res[lam] = run(games, rosters, box, n, spm.coef_, spm.intercept_, repl, out_set, lam=lam)
        print(f"lam {lam} done", flush=True)
    # same online ridge without the prior (mu = 0), Out removed, as the like-for-like reference
    res["noprior"] = run(games, rosters, box, n, np.zeros(len(STATS)), 0.0, 0.0, out_set, lam=10.0)
    pr = pd.DataFrame({"game_id": games.game_id, "pri10": res[10.0] / 5, "pri30": res[30.0] / 5, "nopri": res["noprior"] / 5})
    pr.to_csv(PROCESSED_DIR / "prior_ridge.csv.gz", index=False)

    base = scalar_table().dropna(subset=SCALARS).reset_index(drop=True)
    av = pd.read_csv(PROCESSED_DIR / "avail_features.csv.gz", dtype={"game_id": str})
    d = base.merge(av[av.cutoff == 60].drop(columns=["season", "g"]), on="game_id", how="left")
    ok = d.a1_home.notna()
    d.loc[ok, "p1_prev"] = (d.a1_home - d.a1_away)[ok] / 100.0
    d.loc[ok, "p3_prev"] = (d.a3_home - d.a3_away)[ok] / 5.0
    d["min_lost"] = (d.min_lost_home - d.min_lost_away).fillna(0)
    d["n_out"] = (d.n_out_home - d.n_out_away).fillna(0)
    d = d.merge(pr, on="game_id", how="left")
    for c in ("pri10", "pri30", "nopri"):
        d[c] = d[c].fillna(d.p3_prev)
    cols0 = SCALARS + ["min_lost", "n_out"]
    y = d.home_win.to_numpy()
    p0 = fit_predict(d, cols0)
    t = ~np.isnan(p0)
    mk = market_table()
    mm = d[["date", "home", "away"]].merge(mk[mk.market_src == "close"], on=["date", "home", "away"], how="left").p_market.to_numpy()
    c = t & ~np.isnan(mm)
    rng = np.random.default_rng(0)
    no_p3 = [x for x in cols0 if x != "p3_prev"]
    mon = pd.to_datetime(d.date).dt.month.to_numpy()
    print("| variant | outcome gain | interval | seasons > 0 | Oct-Nov | Dec-Apr | KL gain | KL interval |\n|---|---|---|---|---|---|---|---|")
    for name, cols in {"+ prior ridge lam 10": cols0 + ["pri10"], "+ prior ridge lam 30": cols0 + ["pri30"], "+ no-prior ridge (Out removed)": cols0 + ["nopri"],
                       "prior ridge 10 instead of p3": no_p3 + ["pri10"], "prior ridge 30 instead of p3": no_p3 + ["pri30"]}.items():
        p = fit_predict(d, cols)
        g = (ll(y, np.where(t, p0, .5)) - ll(y, np.where(t, p, .5)))[t]
        lo, hi = boot_ci(g, d.date.to_numpy()[t], rng)
        ss = d.season.to_numpy()[t]
        pos = sum(g[ss == s].mean() > 0 for s in TEST_SEASONS)
        gk = (kl(mm[c], p0[c]) - kl(mm[c], p[c]))
        kl_lo, kl_hi = boot(gk, d.date.to_numpy()[c], rng)
        print(f"| {name} | {g.mean():+.4f} | {lo:+.4f} to {hi:+.4f} | {pos}/5 | {g[np.isin(mon[t], [10, 11])].mean():+.4f} | {g[~np.isin(mon[t], [10, 11])].mean():+.4f} | {gk.mean():+.4f} | {kl_lo:+.4f} to {kl_hi:+.4f} |", flush=True)


if __name__ == "__main__":
    main()
