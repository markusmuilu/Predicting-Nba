"""
Star-rest model (career-session suggestion): P(plays) for rotation players the T-60 injury report does NOT list as Out
or Doubtful, from load and late-season context, and a game input that says how much strength is at risk of an unlisted
rest. Targets the last weeks of the season, where the gap to the close is largest.

Player-game rows (point-in-time, from the logs of earlier games):
  candidates   the team's 8 best players by value x season minutes among those who played in its last 10 games
  target       played (minutes > 0)
  inputs       listed Questionable / Probable / Available at T-60; season minutes; rank on team; minutes in the last 3
               games; team games in the last 4 and 7 days; back-to-back; games left; team eliminated; team clinched;
               games left x clinched, x eliminated; player's unlisted-DNP rate this season and last season's last 15
               days; seasons in the league (veteran proxy, from logs since 2012-13)
  model        logistic regression fitted per fold on seasons before the validation season (report data from 2018-19)
Game input: rest_risk = sum over candidates of value x season minutes x (1 - P) / 48, home minus away; late_rest_risk is
the same multiplied by an indicator of the last 15 days. Screened on top of the availability v2 logreg.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from research.avail_variants import fit_predict
from research.config import PROCESSED_DIR
from research.rotation_variants import load_logs
from research.standings_variants import standings_features
from research.walkforward import SCALARS, TEST_SEASONS, prev_season, scalar_table
from research.walkforward_report import boot_ci, ll

XCOLS = ["q", "prob", "avail", "sea_min", "rank", "min3", "g4", "g7", "b2b", "left", "elim", "lock", "left_lock", "left_elim", "dnp_rate", "dnp_prev_late", "vet", "late"]


def player_rows(d, listed, team_st):
    first_season = d.groupby("PLAYER_ID").season.min()
    status = {(r.game_id, r.player_id): r.status for r in listed.itertuples()}
    rows = []
    prev_late_rate = {}
    for season, sd in d.groupby("season"):
        cum_gs, cum_min = {}, {}
        hist = {}
        tm_min, tm_n = {}, {}
        dnp_un, cand_n = {}, {}
        last_day = sd.GAME_DATE.max()
        late_dnp, late_n = {}, {}
        for date, dg in sd.groupby("GAME_DATE", sort=True):
            dt = pd.Timestamp(date)
            days_left = (pd.Timestamp(last_day) - dt).days
            for (gid, team), tg in dg.groupby(["GAME_ID", "TEAM_ABBREVIATION"]):
                h = hist.setdefault(team, [])
                act = dict(zip(tg.PLAYER_ID, tg.MIN))
                if len(h) >= 5:
                    cand = {p for _, _, m in h[-10:] for p in m}
                    val = {p: cum_gs.get(p, 0.0) / (cum_min.get(p, 0.0) + 300.0) for p in cand}
                    sea = {p: tm_min[(team, p)] / max(len(h), 1) for p in cand}
                    top = sorted(cand, key=lambda p: -val[p] * sea[p])[:8]
                    dates = [x for x, _, _ in h]
                    g4 = sum((dt - x).days <= 3 for x in dates)
                    g7 = sum((dt - x).days <= 6 for x in dates)
                    b2b = float((dt - dates[-1]).days == 1)
                    st = team_st.get((gid, team), {"elim": 0.0, "lock": 0.0, "left": 40})
                    for rank, p in enumerate(top, 1):
                        s = status.get((gid, p), "")
                        if s in ("Out", "Doubtful"):
                            continue
                        min3 = np.mean([m.get(p, 0.0) for _, _, m in h[-3:]])
                        played = float(act.get(p, 0.0) > 0)
                        rows.append(dict(game_id=gid, team=team, season=season, player=p, played=played, w=val[p] * sea[p] / 48.0,
                                         q=float(s == "Questionable"), prob=float(s == "Probable"), avail=float(s == "Available"),
                                         sea_min=sea[p] / 36, rank=rank / 8, min3=min3 / 36, g4=g4, g7=g7, b2b=b2b,
                                         left=min(st["left"], 20) / 20, elim=st["elim"], lock=st["lock"],
                                         left_lock=st["lock"] * (1 - min(st["left"], 20) / 20), left_elim=st["elim"] * (1 - min(st["left"], 20) / 20),
                                         dnp_rate=dnp_un.get(p, 0) / (cand_n.get(p, 0) + 5), dnp_prev_late=prev_late_rate.get(p, 0.0),
                                         vet=min(int(season[:4]) - int(first_season[p][:4]), 12) / 12, late=float(days_left <= 14)))
                        if s == "":
                            cand_n[p] = cand_n.get(p, 0) + 1
                            dnp_un[p] = dnp_un.get(p, 0) + (1 - played)
                            if days_left <= 14:
                                late_n[p] = late_n.get(p, 0) + 1
                                late_dnp[p] = late_dnp.get(p, 0) + (1 - played)
                h.append((dt, gid, {p: m for p, m in act.items() if m > 0}))
                for p, m in act.items():
                    if m > 0:
                        tm_min[(team, p)] = tm_min.get((team, p), 0.0) + m
            for r in dg.itertuples():
                cum_gs[r.PLAYER_ID] = cum_gs.get(r.PLAYER_ID, 0.0) + r.gs
                cum_min[r.PLAYER_ID] = cum_min.get(r.PLAYER_ID, 0.0) + r.MIN
        prev_late_rate = {p: late_dnp[p] / (late_n[p] + 2) for p in late_n}
    return pd.DataFrame(rows)


def main():
    logs = load_logs()
    logs = logs[logs.season >= "2017-18"]
    listed = pd.read_pickle(PROCESSED_DIR / "avail_listed.pkl")
    listed = listed[listed.cutoff == 60][["game_id", "player_id", "status"]].dropna()
    listed["game_id"] = listed.game_id.astype(str).str.zfill(10)
    listed["player_id"] = listed.player_id.astype(int)
    games = pd.read_csv(PROCESSED_DIR / "dl_games.csv", dtype={"game_id": str})
    _, ts = standings_features(games, per_team=True)
    team_st = {(r.game_id, r.team): {"elim": r.elim, "lock": r.lock, "left": r.left} for r in ts.itertuples()}
    R = player_rows(logs, listed, team_st)
    R = R[R.season >= "2018-19"]
    print(f"{len(R)} player-games; unlisted DNP rate {1 - R[(R.q + R.prob + R.avail) == 0].played.mean():.3f}; last 14 days {1 - R[R.late == 1].played.mean():.3f}")
    R["p"] = np.nan
    for test in TEST_SEASONS:
        v = prev_season(test)
        tr = (R.season < v).to_numpy()
        te = (R.season == test).to_numpy()
        sc = StandardScaler().fit(R.loc[tr, XCOLS])
        m = LogisticRegression(C=1.0, max_iter=3000).fit(sc.transform(R.loc[tr, XCOLS]), R.played[tr])
        R.loc[te, "p"] = m.predict_proba(sc.transform(R.loc[te, XCOLS]))[:, 1]
        # validation season too (scored by the screen's C choice): predict with the same model, trained before it
        R.loc[(R.season == v).to_numpy(), "p_v_" + test] = m.predict_proba(sc.transform(R.loc[(R.season == v).to_numpy(), XCOLS]))[:, 1]
        t = R[te]
        base = np.clip(t.played.mean(), 1e-6, 1)
        print(f"rest model {test}: log loss {ll(t.played.to_numpy(), t.p.to_numpy()).mean():.4f} vs constant {ll(t.played.to_numpy(), np.full(len(t), base)).mean():.4f}; last 14 days {ll(t.played[t.late == 1].to_numpy(), t.p[t.late == 1].to_numpy()).mean():.4f} vs {ll(t.played[t.late == 1].to_numpy(), np.full((t.late == 1).sum(), base)).mean():.4f}")
    # one P per row for the screen: the fold's model for its own test season, the earliest-trained model elsewhere
    R["p_all"] = R.p
    for test in TEST_SEASONS:
        c = "p_v_" + test
        R["p_all"] = R.p_all.fillna(R[c])
    R = R.dropna(subset=["p_all"])
    R["risk"] = R.w * (1 - R.p_all)
    R["late_risk"] = R.risk * R.late
    tf = R.groupby(["game_id", "team"])[["risk", "late_risk"]].sum().reset_index()
    tf.to_csv(PROCESSED_DIR / "rest_risk.csv.gz", index=False)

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
    d["rest_risk"] = (d.risk_h - d.risk_a).fillna(0)
    d["late_rest_risk"] = (d.late_risk_h - d.late_risk_a).fillna(0)
    cols0 = SCALARS + ["min_lost", "n_out"]
    y = d.home_win.to_numpy()
    p0 = fit_predict(d, cols0)
    t = ~np.isnan(p0)
    l0 = ll(y, np.where(t, p0, 0.5))
    mon = pd.to_datetime(d.date).dt.month.to_numpy()
    last = d.groupby("season").date.transform("max")
    dl = (pd.to_datetime(last) - pd.to_datetime(d.date)).dt.days.to_numpy()
    rng = np.random.default_rng(0)
    print("| extra | gain | interval | seasons > 0 | Mar-Apr | last 14 days |\n|---|---|---|---|---|---|")
    for name, extra in {"rest risk": ["rest_risk"], "rest risk + late": ["rest_risk", "late_rest_risk"], "late only": ["late_rest_risk"]}.items():
        p = fit_predict(d, cols0 + extra)
        g = (l0 - ll(y, np.where(t, p, 0.5)))[t]
        lo, hi = boot_ci(g, d.date.to_numpy()[t], rng)
        ss, mm, dd = d.season.to_numpy()[t], mon[t], dl[t]
        pos = sum(g[ss == s].mean() > 0 for s in TEST_SEASONS)
        print(f"| {name} | {g.mean():+.4f} | {lo:+.4f} to {hi:+.4f} | {pos}/5 | {g[np.isin(mm, [3, 4])].mean():+.4f} | {g[dd <= 13].mean():+.4f} (n={(dd <= 13).sum()}) |", flush=True)


if __name__ == "__main__":
    main()
