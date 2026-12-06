"""
Gradient boosting as a binary home-win classifier (his request 6 Dec): XGBoost and LightGBM, plain and as residual
boosters on top of the logistic regression (init score = the logreg logit, so trees only learn corrections, a common
way boosting helps when the signal is mostly linear). Walk-forward like the logreg screen; tree settings chosen on the
validation season from a small grid (depth 2-3, strong regularisation, early stopping on validation).
Inputs: base (7 scalars + availability v2) and ext (base + screened extras + prior ridge lam 30 + three-point luck).
Outcome gain over the logreg on base, and KL to the close.
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from research.config import PROCESSED_DIR
from research.kl_screen import boot, kl
from research.luck_variants import team_luck
from research.model_alternatives import BASE, EXT, folds, table
from research.walkforward import TEST_SEASONS
from research.walkforward_report import boot_ci, ll, market_table

C_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]


def logreg_logits(d, cols, tr, va):
    sc = StandardScaler().fit(d.loc[tr, cols].fillna(0))
    X = sc.transform(d[cols].fillna(0))
    y = d.home_win.to_numpy()
    best = min(((ll(y[va], LogisticRegression(C=C, max_iter=3000).fit(X[tr], y[tr]).predict_proba(X[va])[:, 1]).mean(), C) for C in C_GRID))
    m = LogisticRegression(C=best[1], max_iter=3000).fit(X[tr], y[tr])
    return m.decision_function(X)


def run(d, lib, cols, resid):
    out = np.full(len(d), np.nan)
    y = d.home_win.to_numpy()
    X = d[cols].astype(float).to_numpy()
    for test, tr, va, te in folds(d):
        z = logreg_logits(d, BASE, tr, va) if resid else np.zeros(len(d))
        best = None
        for depth in (2, 3):
            for mcw in (100, 400):
                if lib == "xgb":
                    m = xgb.XGBClassifier(n_estimators=3000, learning_rate=0.02, max_depth=depth, min_child_weight=mcw / 4, subsample=0.8,
                                          colsample_bytree=0.8, reg_lambda=10.0, early_stopping_rounds=150, eval_metric="logloss", verbosity=0)
                    m.fit(X[tr], y[tr], base_margin=z[tr], eval_set=[(X[va], y[va])], base_margin_eval_set=[z[va]], verbose=False)
                    pv = 1 / (1 + np.exp(-m.predict(X[va], output_margin=True, base_margin=z[va])))
                    pt = 1 / (1 + np.exp(-m.predict(X[te], output_margin=True, base_margin=z[te])))
                else:
                    m = lgb.LGBMClassifier(n_estimators=3000, learning_rate=0.02, num_leaves=2 ** depth - 1, max_depth=depth, min_child_samples=mcw,
                                           subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=10.0, verbose=-1)
                    m.fit(X[tr], y[tr], init_score=z[tr], eval_set=[(X[va], y[va])], eval_init_score=[z[va]], callbacks=[lgb.early_stopping(150, verbose=False)])
                    pv = 1 / (1 + np.exp(-(m.predict(X[va], raw_score=True) + z[va])))
                    pt = 1 / (1 + np.exp(-(m.predict(X[te], raw_score=True) + z[te])))
                l = ll(y[va], np.clip(pv, 1e-6, 1 - 1e-6)).mean()
                if best is None or l < best[0]:
                    best = (l, pt)
        out[te] = np.clip(best[1], 1e-6, 1 - 1e-6)
    return out


def main():
    d = table()
    pr = pd.read_csv(PROCESSED_DIR / "prior_ridge.csv.gz", dtype={"game_id": str})[["game_id", "pri30"]]
    d = d.merge(pr, on="game_id", how="left")
    d["pri30"] = d.pri30.fillna(d.p3_prev)
    tl = team_luck()
    d = d.merge(tl.add_suffix("_lh"), left_on=["game_id", "home"], right_on=["game_id_lh", "team_lh"], how="left")
    d = d.merge(tl.add_suffix("_la"), left_on=["game_id", "away"], right_on=["game_id_la", "team_la"], how="left")
    d["opp_luck"] = ((d.opp_luck_lh - d.opp_luck_la) / 10).fillna(0)
    ext = EXT + ["pri30", "opp_luck"]
    y = d.home_win.to_numpy()
    p0 = np.full(len(d), np.nan)
    for test, tr, va, te in folds(d):
        p0[te] = 1 / (1 + np.exp(-logreg_logits(d, BASE, tr, va)[te]))
    t = ~np.isnan(p0)
    mk = market_table()
    mm = d[["date", "home", "away"]].merge(mk[mk.market_src == "close"], on=["date", "home", "away"], how="left").p_market.to_numpy()
    c = t & ~np.isnan(mm)
    rng = np.random.default_rng(0)
    mon = pd.to_datetime(d.date).dt.month.to_numpy()
    print(f"logreg base pooled {ll(y[t], p0[t]).mean():.4f}")
    print("| model | inputs | outcome gain | interval | seasons > 0 | Dec-Apr | KL gain | KL interval |\n|---|---|---|---|---|---|---|---|")
    for lib in ("xgb", "lgb"):
        for cname, cols in (("base", BASE), ("ext", ext)):
            for resid in (False, True):
                p = run(d, lib, cols, resid)
                g = (ll(y, np.where(t, p0, .5)) - ll(y, np.where(t, p, .5)))[t]
                lo, hi = boot_ci(g, d.date.to_numpy()[t], rng)
                ss = d.season.to_numpy()[t]
                pos = sum(g[ss == s].mean() > 0 for s in TEST_SEASONS)
                gk = kl(mm[c], p0[c]) - kl(mm[c], p[c])
                kl_lo, kl_hi = boot(gk, d.date.to_numpy()[c], rng)
                name = f"{lib} {'residual on logreg' if resid else 'plain'}"
                print(f"| {name} | {cname} | {g.mean():+.4f} | {lo:+.4f} to {hi:+.4f} | {pos}/5 | {g[~np.isin(mon[t], [10, 11])].mean():+.4f} | {gk.mean():+.4f} | {kl_lo:+.4f} to {kl_hi:+.4f} |", flush=True)


if __name__ == "__main__":
    main()
