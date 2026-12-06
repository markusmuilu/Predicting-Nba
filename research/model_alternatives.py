"""
Model families on the same inputs (his question 6 Dec: gradient boosting instead of logreg or the network; predict the
point margin and take the winner from it). Walk-forward like the logreg screen: per test season, train on 12 seasons
before the validation season, choose hyperparameters / stop on the validation season, score the test season.

Inputs: base = the 7 scalars + availability v2 (minutes lost, players out, adjusted ratings at T-60);
        ext  = base + rotation (top-3 share shift, rotation shift), recent form (5, 10), rest risk, late-season
               standings diffs, days left, month: the screened features, in case trees find interactions linear missed.
Models: logreg (C on validation); LightGBM classifier (small trees, early stopping on validation);
        margin ridge: linear regression on the point margin, p = Phi(margin / sigma), sigma fitted on validation;
        margin LightGBM likewise; logreg + margin-ridge logit average.
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import norm
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from research.config import PROCESSED_DIR
from research.walkforward import SCALARS, TEST_SEASONS, prev_season, scalar_table, train_seasons
from research.walkforward_report import boot_ci, ll
from research.standings_variants import standings_features

C_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]


def table():
    base = scalar_table().dropna(subset=SCALARS).reset_index(drop=True)
    g = pd.read_csv(PROCESSED_DIR / "dl_games.csv", dtype={"game_id": str})
    mcol = [c for c in g.columns if "margin" in c.lower() or c in ("pts_home", "pts_away", "home_pts", "away_pts")]
    av = pd.read_csv(PROCESSED_DIR / "avail_features.csv.gz", dtype={"game_id": str})
    d = base.merge(av[av.cutoff == 60].drop(columns=["season", "g"]), on="game_id", how="left")
    ok = d.a1_home.notna()
    d.loc[ok, "p1_prev"] = (d.a1_home - d.a1_away)[ok] / 100.0
    d.loc[ok, "p3_prev"] = (d.a3_home - d.a3_away)[ok] / 5.0
    d["min_lost"] = (d.min_lost_home - d.min_lost_away).fillna(0)
    d["n_out"] = (d.n_out_home - d.n_out_away).fillna(0)
    rot = pd.read_csv(PROCESSED_DIR / "rotation_features.csv.gz", dtype={"game_id": str})[["game_id", "rot_shift", "top3_shift"]]
    d = d.merge(rot, on="game_id", how="left")
    rr = pd.read_csv(PROCESSED_DIR / "rest_risk.csv.gz", dtype={"game_id": str})
    d = d.merge(rr.add_suffix("_h"), left_on=["game_id", "home"], right_on=["game_id_h", "team_h"], how="left")
    d = d.merge(rr.add_suffix("_a"), left_on=["game_id", "away"], right_on=["game_id_a", "team_a"], how="left")
    d["rest_risk"] = (d.risk_h - d.risk_a)
    from research.form_variants import team_form
    tf = team_form()
    d = d.merge(tf.add_suffix("_fh"), left_on=["game_id", "home"], right_on=["game_id_fh", "team_fh"], how="left")
    d = d.merge(tf.add_suffix("_fa"), left_on=["game_id", "away"], right_on=["game_id_fa", "team_fa"], how="left")
    d["form5"], d["form10"] = d.form5_fh - d.form5_fa, d.form10_fh - d.form10_fa
    d = d.merge(standings_features(g), on="game_id", how="left")
    last = d.groupby("season").date.transform("max")
    d["days_left"] = (pd.to_datetime(last) - pd.to_datetime(d.date)).dt.days
    d["month"] = (pd.to_datetime(d.date).dt.month - 10) % 12
    # point margin from the team logs
    from research.config import RAW_DIR
    t = pd.concat([pd.read_csv(f, dtype={"GAME_ID": str}, usecols=["GAME_ID", "TEAM_ABBREVIATION", "PTS"]) for f in sorted(RAW_DIR.glob("nba_gamelog_T_20*.csv"))])
    ph = t.rename(columns={"GAME_ID": "game_id", "TEAM_ABBREVIATION": "home", "PTS": "pts_h"})
    pa = t.rename(columns={"GAME_ID": "game_id", "TEAM_ABBREVIATION": "away", "PTS": "pts_a"})
    d = d.merge(ph, on=["game_id", "home"], how="left").merge(pa, on=["game_id", "away"], how="left")
    d["margin"] = d.pts_h - d.pts_a
    return d


BASE = SCALARS + ["min_lost", "n_out"]
EXT = BASE + ["rot_shift", "top3_shift", "form5", "form10", "rest_risk", "elim_diff", "lock_diff", "stakes_diff", "gb10_diff", "gb6_diff", "days_left", "month"]


def folds(d):
    for test in TEST_SEASONS:
        v = prev_season(test)
        tr = d.sstart.isin(train_seasons(v, 12)).to_numpy() & d.margin.notna().to_numpy()
        yield test, tr, (d.season == v).to_numpy(), (d.season == test).to_numpy()


def run(d, kind, cols):
    out = np.full(len(d), np.nan)
    X0 = d[cols].astype(float)
    y, m = d.home_win.to_numpy(), d.margin.to_numpy()
    for test, tr, va, te in folds(d):
        if kind.startswith("lgb"):
            X = X0.to_numpy()
            params = dict(learning_rate=0.03, num_leaves=7, min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                          reg_lambda=5.0, n_estimators=3000, verbose=-1)
            if kind == "lgb":
                mdl = lgb.LGBMClassifier(**params).fit(X[tr], y[tr], eval_set=[(X[va], y[va])], callbacks=[lgb.early_stopping(100, verbose=False)])
                out[te] = mdl.predict_proba(X[te])[:, 1]
                continue
            mdl = lgb.LGBMRegressor(**params).fit(X[tr], m[tr], eval_set=[(X[va], m[va])], callbacks=[lgb.early_stopping(100, verbose=False)])
            mv, mt = mdl.predict(X[va]), mdl.predict(X[te])
        else:
            sc = StandardScaler().fit(X0[tr].fillna(0))
            X = sc.transform(X0.fillna(0))
            if kind == "logreg":
                best = min(((ll(y[va], LogisticRegression(C=C, max_iter=3000).fit(X[tr], y[tr]).predict_proba(X[va])[:, 1]).mean(), C) for C in C_GRID))
                out[te] = LogisticRegression(C=best[1], max_iter=3000).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
                continue
            mdl = Ridge(alpha=10.0).fit(X[tr], m[tr])
            mv, mt = mdl.predict(X[va]), mdl.predict(X[te])
        s = minimize_scalar(lambda s: ll(y[va], np.clip(norm.cdf(mv / s), 1e-6, 1 - 1e-6)).mean(), bounds=(4, 25), method="bounded").x
        out[te] = np.clip(norm.cdf(mt / s), 1e-6, 1 - 1e-6)
    return out


def main():
    d = table()
    y = d.home_win.to_numpy()
    rng = np.random.default_rng(0)
    p0 = run(d, "logreg", BASE)
    t = ~np.isnan(p0)
    l0 = ll(y[t], p0[t])
    mon = pd.to_datetime(d.date).dt.month.to_numpy()[t]
    print(f"logreg base pooled {l0.mean():.4f} on {t.sum()} games")
    print("| model | inputs | pooled | gain over logreg base | interval | seasons > 0 | Dec-Apr |\n|---|---|---|---|---|---|---|")
    P = {}
    for kind, cname, cols in [("logreg", "ext", EXT), ("lgb", "base", BASE), ("lgb", "ext", EXT), ("ridge_margin", "base", BASE), ("ridge_margin", "ext", EXT),
                              ("lgb_margin", "base", BASE), ("lgb_margin", "ext", EXT)]:
        p = run(d, kind, cols)
        P[(kind, cname)] = p
        g = l0 - ll(y[t], p[t])
        lo, hi = boot_ci(g, d.date.to_numpy()[t], rng)
        ss = d.season.to_numpy()[t]
        pos = sum(g[ss == s].mean() > 0 for s in TEST_SEASONS)
        print(f"| {kind} | {cname} | {ll(y[t], p[t]).mean():.4f} | {g.mean():+.4f} | {lo:+.4f} to {hi:+.4f} | {pos}/5 | {g[~np.isin(mon, [10, 11])].mean():+.4f} |", flush=True)
    lg = lambda p: np.log(p / (1 - p))
    pa = 1 / (1 + np.exp(-(lg(np.clip(p0, 1e-6, 1 - 1e-6)) + lg(P[("ridge_margin", "base")])) / 2))
    g = l0 - ll(y[t], pa[t])
    lo, hi = boot_ci(g, d.date.to_numpy()[t], rng)
    print(f"| logreg + margin ridge average | base | {ll(y[t], pa[t]).mean():.4f} | {g.mean():+.4f} | {lo:+.4f} to {hi:+.4f} | - | - |")
    d.assign(p_margin_ridge=P[("ridge_margin", "base")])[["game_id", "p_margin_ridge"]].to_csv(PROCESSED_DIR / "margin_ridge_preds.csv.gz", index=False)


if __name__ == "__main__":
    main()
