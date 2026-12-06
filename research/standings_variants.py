"""
Late-season motivation from the standings, screened with logistic regression on top of the availability columns
(logreg_w12_avail2), after the walk-forward segments showed April carrying about a quarter of the gap to the close.
Point-in-time standings before each game day (results of earlier days only). Per team:
  eliminated  cannot reach 10th place in its conference (max possible wins < current 10th place wins)
  locked      cannot fall below its current playoff tier: clinched a top-6 place (wins > 7th place's max possible)
  gb10, gb6   games behind 10th and 6th place (0 if ahead), scaled
  stakes      1 if neither eliminated nor locked
All multiplied by the share of the season played above 0.75 (zero before about mid-March), so they only act late.
Game-level inputs: home minus away. Conferences from team codes (stable since 2012-13).
"""
import numpy as np
import pandas as pd

from research.avail_variants import fit_predict
from research.config import PROCESSED_DIR
from research.walkforward import SCALARS, TEST_SEASONS, scalar_table
from research.walkforward_report import boot_ci, ll

EAST = {"ATL", "BOS", "BKN", "CHA", "CHI", "CLE", "DET", "IND", "MIA", "MIL", "NYK", "ORL", "PHI", "TOR", "WAS"}


def standings_features(games, per_team=False):
    g = games.sort_values(["date", "game_id"]).reset_index(drop=True)
    rows = {}
    team_rows = {}
    for season, sg in g.groupby("season", sort=False):
        teams = sorted(set(sg.home) | set(sg.away))
        total = {t: int(((sg.home == t) | (sg.away == t)).sum()) for t in teams}
        w = {t: 0 for t in teams}
        p = {t: 0 for t in teams}
        for date, dg in sg.groupby("date", sort=True):
            conf = {c: [t for t in teams if (t in EAST) == c] for c in (True, False)}
            feats = {}
            maxw_all, w10_all, lock_all = {}, {}, {}
            for c, ts in conf.items():
                order = sorted(ts, key=lambda t: -w[t] / max(p[t], 1))
                maxw = {t: w[t] + total[t] - p[t] for t in ts}
                def at(k):
                    return order[k - 1] if len(order) >= k else order[-1]
                w10, w7 = w[at(10)], at(7)
                for t in ts:
                    elim = maxw[t] < w10
                    lock = w[t] > maxw[w7] and order.index(t) < 6
                    gb10 = max(0.0, ((w[at(10)] - w[t]) - (p[at(10)] - w[at(10)] - (p[t] - w[t]))) / 2)
                    gb6 = max(0.0, ((w[at(6)] - w[t]) - (p[at(6)] - w[at(6)] - (p[t] - w[t]))) / 2)
                    late = max(0.0, p[t] / max(total[t], 1) - 0.75) * 4
                    maxw_all[t], w10_all[t], lock_all[t] = maxw[t], w10, float(lock)
                    feats[t] = {"elim": late * elim, "lock": late * lock, "stakes": late * (not elim and not lock),
                                "gb10": late * gb10 / 10, "gb6": late * gb6 / 10}
            for r in dg.itertuples():
                rows[r.game_id] = {f"{k}_diff": feats[r.home][k] - feats[r.away][k] for k in feats[r.home]}
                rows[r.game_id]["late"] = max(0.0, p[r.home] / max(total[r.home], 1) - 0.75) * 4
                for t in (r.home, r.away):
                    team_rows[(r.game_id, t)] = {"elim": float(maxw_all[t] < w10_all[t]), "lock": lock_all[t], "left": total[t] - p[t]}
            for r in dg.itertuples():
                p[r.home] += 1; p[r.away] += 1
                if r.home_win: w[r.home] += 1
                else: w[r.away] += 1
    df = pd.DataFrame.from_dict(rows, orient="index").rename_axis("game_id").reset_index()
    if per_team:
        tr = pd.DataFrame.from_dict(team_rows, orient="index")
        tr.index = pd.MultiIndex.from_tuples(tr.index, names=["game_id", "team"])
        return df, tr.reset_index()
    return df


def main():
    base = scalar_table().dropna(subset=SCALARS).reset_index(drop=True)
    av = pd.read_csv(PROCESSED_DIR / "avail_features.csv.gz", dtype={"game_id": str})
    av = av[av.cutoff == 60].drop(columns=["season", "g"])
    d = base.merge(av, on="game_id", how="left")
    ok = d.a1_home.notna()
    d.loc[ok, "p1_prev"] = (d.a1_home - d.a1_away)[ok] / 100.0
    d.loc[ok, "p3_prev"] = (d.a3_home - d.a3_away)[ok] / 5.0
    d["min_lost"] = (d.min_lost_home - d.min_lost_away).fillna(0)
    d["n_out"] = (d.n_out_home - d.n_out_away).fillna(0)
    all_games = pd.read_csv(PROCESSED_DIR / "dl_games.csv", dtype={"game_id": str})
    d = d.merge(standings_features(all_games), on="game_id", how="left").fillna({c: 0 for c in ["elim_diff", "lock_diff", "stakes_diff", "gb10_diff", "gb6_diff", "late"]})
    # late-season interactions with the strength inputs: the market shades favourites differently in April
    for c in ("p1_prev", "p3_prev", "elo_diff", "n_out", "min_lost"):
        d[f"{c}_x_late"] = d[c] * d["late"]
    cols0 = SCALARS + ["min_lost", "n_out"]
    sets = {"eliminated, locked, stakes": ["elim_diff", "lock_diff", "stakes_diff"], "games behind 10th and 6th": ["gb10_diff", "gb6_diff"],
            "all standings": ["elim_diff", "lock_diff", "stakes_diff", "gb10_diff", "gb6_diff"],
            "late x strength interactions": ["p1_prev_x_late", "p3_prev_x_late", "elo_diff_x_late", "n_out_x_late", "min_lost_x_late"],
            "standings + interactions": ["elim_diff", "lock_diff", "stakes_diff", "gb10_diff", "gb6_diff", "p1_prev_x_late", "p3_prev_x_late", "elo_diff_x_late", "n_out_x_late", "min_lost_x_late"]}
    y = d.home_win.to_numpy()
    p0 = fit_predict(d, cols0)
    t = ~np.isnan(p0)
    l0 = ll(y[t], p0[t])
    mon = pd.to_datetime(d.date).dt.month.to_numpy()[t]
    rng = np.random.default_rng(0)
    print(f"baseline logreg_w12_avail2 columns, pooled {l0.mean():.4f}; Mar-Apr games {np.isin(mon, [3, 4]).sum()}")
    print("| extra | gain | interval | seasons > 0 | Mar-Apr gain | Apr gain |\n|---|---|---|---|---|---|")
    for name, extra in sets.items():
        p = fit_predict(d, cols0 + extra)
        g = l0 - ll(y[t], p[t])
        lo, hi = boot_ci(g, d.date.to_numpy()[t], rng)
        ss = d.season.to_numpy()[t]
        pos = sum(g[ss == s].mean() > 0 for s in TEST_SEASONS)
        print(f"| {name} | {g.mean():+.4f} | {lo:+.4f} to {hi:+.4f} | {pos}/5 | {g[np.isin(mon, [3, 4])].mean():+.4f} | {g[mon == 4].mean():+.4f} |", flush=True)


if __name__ == "__main__":
    main()
