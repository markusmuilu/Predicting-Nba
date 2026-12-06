"""
Is an edge easier against the spread than the moneyline? Closing spreads and totals 2022-23..2025-26 from the public
sqlite (data/raw/odds_hist/OddsData.sqlite; Spread is the home team's line as a favourite margin: positive = home favoured
by that many, checked against ML signs below). Model margins: the margin ridge (research/model_alternatives.py, base
inputs, walk-forward) and the best network's win probability converted to a margin with sigma fitted on the season.
Reports: margin RMSE of model vs spread, whether the model adds to the spread (regression of the actual margin on both),
and the against-the-spread hit rate when betting the model's side (break-even at -110 is 52.4 %), overall and when
the model disagrees with the line by 2+ / 4+ points.
"""
import sqlite3

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler

from research.config import RAW_DIR
from research.model_alternatives import BASE, folds, table
from research.walkforward_report import wide_table


def spreads():
    c = sqlite3.connect(RAW_DIR / "odds_hist" / "OddsData.sqlite")
    fr = []
    for t in ["odds_2022-23_new", "odds_2023-24_new", "2024-25", "odds_2025-26"]:
        fr.append(pd.read_sql(f'select Date, Home, Away, Spread, OU, ML_Home, ML_Away, Win_Margin from "{t}"', c))
    s = pd.concat(fr)
    t = pd.concat([pd.read_csv(f, usecols=["TEAM_ABBREVIATION", "TEAM_NAME"]) for f in sorted(RAW_DIR.glob("nba_gamelog_T_202*.csv"))]).drop_duplicates()
    names = dict(zip(t.TEAM_NAME, t.TEAM_ABBREVIATION))
    names.update({"Los Angeles Clippers": "LAC", "LA Clippers": "LAC"})
    s["home"], s["away"] = s.Home.map(names), s.Away.map(names)
    s["date"] = pd.to_datetime(s.Date).dt.strftime("%Y-%m-%d")
    return s.dropna(subset=["home", "away", "Spread"])


def main():
    d = table()
    mr = np.full(len(d), np.nan)
    X0 = d[BASE].astype(float)
    for test, tr, va, te in folds(d):
        sc = StandardScaler().fit(X0[tr].fillna(0))
        X = sc.transform(X0.fillna(0))
        mr[te] = Ridge(alpha=10.0).fit(X[tr], d.margin.to_numpy()[tr]).predict(X[te])
    d["m_ridge"] = mr
    W = wide_table().reset_index()[["game_id", "both_w12_pr_wide_avail2"]]
    d = d.merge(W, on="game_id", how="left")
    s = spreads()
    x = d.merge(s, on=["date", "home", "away"], how="inner").dropna(subset=["m_ridge", "margin", "both_w12_pr_wide_avail2"])
    # sign convention: home favourite should have ML_Home < 0; check which sign of Spread goes with it
    fav = x.ML_Home < x.ML_Away
    sign = 1 if (x.Spread[fav] > 0).mean() > 0.5 else -1
    x["line"] = sign * x.Spread       # expected home margin by the market
    print(f"{len(x)} games 2022-26 with spread; sign {sign}; home-favourite agreement {((x.line > 0) == fav).mean():.3f}")
    sig = 12.5
    x["m_net"] = sig * norm.ppf(np.clip(x.both_w12_pr_wide_avail2, 1e-4, 1 - 1e-4))
    y = x.margin.to_numpy()
    for name in ("line", "m_ridge", "m_net"):
        print(f"RMSE {name}: {np.sqrt(np.mean((y - x[name]) ** 2)):.3f}")
    lr = LinearRegression().fit(x[["line", "m_net"]], y)
    print("actual margin ~ line + network margin: coef", dict(zip(["line", "m_net"], lr.coef_.round(3))), "intercept", round(lr.intercept_, 2))
    lr2 = LinearRegression().fit(x[["line", "m_ridge"]], y)
    print("actual margin ~ line + ridge margin: coef", dict(zip(["line", "m_ridge"], lr2.coef_.round(3))))
    push = y == x.line
    for name in ("m_ridge", "m_net"):
        diff = x[name] - x.line
        home_cover = (y - x.line) > 0
        pick_home = diff > 0
        win = (pick_home == home_cover) & ~push
        for thr in (0, 2, 4):
            m = (diff.abs() >= thr) & ~push
            print(f"ATS {name} |diff| >= {thr}: n={m.sum()} hit {win[m].mean():.3f}")
    mon = pd.to_datetime(x.date).dt.month
    for lab, m in [("Oct-Nov", mon.isin([10, 11])), ("Dec-Feb", mon.isin([12, 1, 2])), ("Mar-Apr", mon.isin([3, 4]))]:
        diff = x.m_net - x.line
        win = ((diff > 0) == ((y - x.line) > 0)) & ~push
        print(f"ATS m_net {lab}: n={(m & ~push).sum()} hit {win[m & ~push].mean():.3f}; RMSE line {np.sqrt(np.mean((y[m] - x.line[m]) ** 2)):.2f} net {np.sqrt(np.mean((y[m] - x.m_net[m]) ** 2)):.2f}")


if __name__ == "__main__":
    main()


def check():
    """Is the sqlite spread as sharp as its moneyline? And is the ATS result stable per season?"""
    d = table()
    W = wide_table().reset_index()[["game_id", "both_w12_pr_wide_avail2"]]
    x = d.merge(W, on="game_id").merge(spreads(), on=["date", "home", "away"]).dropna(subset=["both_w12_pr_wide_avail2", "margin"])
    x["line"] = x.Spread
    am = lambda o: np.where(o < 0, -o / (-o + 100), 100 / (o + 100))
    ph, pa = am(x.ML_Home.astype(float)), am(x.ML_Away.astype(float))
    x["p_ml"] = ph / (ph + pa)
    y = x.home_win.to_numpy()
    ll = lambda p: -(y * np.log(p) + (1 - y) * np.log(1 - p))
    best = min((ll(np.clip(norm.cdf(x.line / s), 1e-4, 1 - 1e-4)).mean(), s) for s in np.arange(9, 16, 0.25))
    print(f"LL moneyline {ll(np.clip(x.p_ml, 1e-4, 1 - 1e-4)).mean():.4f}; LL spread-implied (sigma {best[1]}) {best[0]:.4f}; LL network {ll(x.both_w12_pr_wide_avail2.to_numpy()).mean():.4f}")
    x["m_ml"] = best[1] * norm.ppf(np.clip(x.p_ml, 1e-4, 1 - 1e-4))
    print(f"mean |spread - ML-implied margin| {np.abs(x.line - x.m_ml).mean():.2f}; RMSE ML-implied margin {np.sqrt(np.mean((x.margin - x.m_ml) ** 2)):.3f} vs spread {np.sqrt(np.mean((x.margin - x.line) ** 2)):.3f}")
    x["m_net"] = 12.5 * norm.ppf(np.clip(x.both_w12_pr_wide_avail2, 1e-4, 1 - 1e-4))
    push = x.margin == x.line
    diff = x.m_net - x.line
    win = ((diff > 0) == ((x.margin - x.line) > 0)) & ~push
    for s in sorted(x.season.unique()):
        m = (x.season == s) & ~push
        m2 = m & (diff.abs() >= 2)
        print(f"{s}: ATS all {win[m].mean():.3f} (n={m.sum()}), |diff|>=2 {win[m2].mean():.3f} (n={m2.sum()})")
    # ATS when using the ML-implied margin instead of the spread as the 'model': does the ML disagree with the spread usefully?
    dm = x.m_ml - x.line
    wm = ((dm > 0) == ((x.margin - x.line) > 0)) & ~push
    print(f"ATS of the moneyline-implied margin vs the spread: |d|>=1 {wm[(dm.abs() >= 1) & ~push].mean():.3f} (n={((dm.abs() >= 1) & ~push).sum()})")
