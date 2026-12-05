"""
Summary of the walk-forward run (research/walkforward.py).

For every model against the baseline (the live main player model on 4 seasons, main_w4), on the
test games all models share:
  - log loss per test season and pooled;
  - the paired difference, baseline minus model, per game (positive = the model is better), with a
    bootstrap interval that resamples whole game days (games on one night are not independent:
    league-wide shocks, shared injuries news), 4,000 draws;
  - the decision rule fixed in the brief before the run: a model counts as better only if the
    pooled interval excludes zero AND at least 4 of 5 test seasons are positive.
Also log loss by calendar month (pooled over folds) and, on games with a recorded Pinnacle price
(2025-26 from January only), each model's log loss minus the de-vigged market's.

Writes results/walkforward/summary.json and summary.md.
"""

import json

import numpy as np
import pandas as pd

from research.config import RAW_DIR, RESULTS_DIR
from research.evaluate import devig

OUT = RESULTS_DIR / "walkforward"
BASE = "main_w4"
N_BOOT = 4000
MONTHS = {10: "Oct", 11: "Nov", 12: "Dec", 1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr"}


def ll(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def wide_table():
    rows = []
    for f in sorted((OUT / "parts").glob("*.csv")):
        model, test = f.stem.rsplit("_", 1)
        d = pd.read_csv(f, dtype={"game_id": str})
        d = d[d.split == "test"].assign(model=model)
        rows.append(d)
    df = pd.concat(rows, ignore_index=True)
    df["game_id"] = df.game_id.str.zfill(10)
    meta = df.drop_duplicates("game_id").set_index("game_id")[["date", "season", "home", "away", "home_win"]]
    p = df.pivot_table(index="game_id", columns="model", values="p_home")
    return meta.join(p, how="inner")


def boot_ci(diff, dates, rng):
    days, inv = np.unique(dates, return_inverse=True)
    s = np.bincount(inv, weights=diff)
    n = np.bincount(inv)
    draws = rng.integers(0, len(days), size=(N_BOOT, len(days)))
    means = s[draws].sum(1) / n[draws].sum(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def market_table():
    """
    Market home-win probability per game, de-vigged. Historical closing moneylines (data/raw/odds_hist, SBR and a
    public SBR-scraped sqlite, fetched 06 Dec; rows with overround above 1.10 dropped as bad) first; for games they
    lack, the old production pipeline's prices (Pinnacle, captured at 12:00 Finnish time on game day, so hours before tip; 2025-26 from January).
    """
    frames = []
    hist = RAW_DIR / "odds_hist" / "odds_hist_clean.csv"
    if hist.exists():
        h = pd.read_csv(hist)
        h = h[(h.in_gamelog_regular_season == 1) & h.home_ml_close.notna() & h.away_ml_close.notna()]
        h = h[(1 / h.home_ml_close + 1 / h.away_ml_close) <= 1.10]
        frames.append(h.assign(p_market=devig(h.home_ml_close, h.away_ml_close), market_src="close")[["date", "home", "away", "p_market", "market_src"]])
    path = RAW_DIR / "history_prediction_history.json"
    if path.exists():
        h = pd.DataFrame(json.loads(path.read_text())).rename(columns={"team": "home", "opponent": "away"})
        h = h[h.home_odds.notna() & h.away_odds.notna()]
        h["p_market"] = devig(h.home_odds.astype(float), h.away_odds.astype(float))
        frames.append(h.assign(market_src="prod_noon_fi")[["date", "home", "away", "p_market", "market_src"]])
    if not frames:
        return None
    return pd.concat(frames).drop_duplicates(["date", "home", "away"], keep="first")


def main():
    W = wide_table()
    models = [c for c in W.columns if c not in ("date", "season", "home", "away", "home_win")]
    complete = W.dropna(subset=models)
    seasons = sorted(complete.season.unique())
    y = complete.home_win.to_numpy()
    L = {m: ll(y, complete[m].to_numpy()) for m in models}
    rng = np.random.default_rng(0)
    res = {"n_games": int(len(complete)), "seasons": seasons, "models": {}, "by_month": {}, "market": None,
           "missing": {m: int(W[m].isna().sum()) for m in models}}
    for m in models:
        r = {"log_loss_pooled": float(L[m].mean()),
             "log_loss_by_season": {s: float(L[m][complete.season == s].mean()) for s in seasons}}
        if m != BASE and BASE in models:
            d = L[BASE] - L[m]
            per = {s: float(d[complete.season == s].mean()) for s in seasons}
            se = {s: float(d[complete.season == s].std(ddof=1) / np.sqrt((complete.season == s).sum())) for s in seasons}
            lo, hi = boot_ci(d, complete.date.to_numpy(), rng)
            pos = sum(v > 0 for v in per.values())
            r["vs_base"] = {"gain_pooled": float(d.mean()), "ci95": [lo, hi], "gain_by_season": per, "se_by_season": se,
                            "seasons_positive": int(pos), "n_seasons": len(seasons),
                            "passes_rule": bool(lo > 0 and pos >= 4 and len(seasons) == 5)}
        res["models"][m] = r
    month = pd.to_datetime(complete.date).dt.month.to_numpy()
    for k, name in MONTHS.items():
        sel = month == k
        if sel.any():
            res["by_month"][name] = {"n": int(sel.sum()), **{m: float(L[m][sel].mean()) for m in models}}
    mk = market_table()
    if mk is not None:
        j = complete.reset_index().merge(mk, on=["date", "home", "away"], how="inner")
        if len(j):
            yj = j.home_win.to_numpy()
            lm = ll(yj, j.p_market.to_numpy())
            mon = pd.to_datetime(j.date).dt.month
            groups = {"all": np.ones(len(j), bool), "Oct-Nov": mon.isin([10, 11]).to_numpy(), "Dec-Apr": mon.isin([12, 1, 2, 3, 4]).to_numpy()}
            groups.update({s_: (j.season == s_).to_numpy() for s_ in sorted(j.season.unique())})
            res["market"] = {"n": int(len(j)), "sources": j.market_src.value_counts().to_dict(), "seasons": sorted(j.season.unique()),
                             "market_log_loss": float(lm.mean()), "groups": {}}
            for gname, gm in groups.items():
                row = {"n": int(gm.sum()), "market": float(lm[gm].mean())}
                for m in models:
                    gap = ll(yj, j[m].to_numpy())[gm] - lm[gm]
                    row[m] = float(gap.mean())
                    row[m + "_se"] = float(gap.std(ddof=1) / np.sqrt(gm.sum()))
                res["market"]["groups"][gname] = row
                for m in models:
                    res["market"][m] = res["market"]["groups"]["all"][m]
    res["comparisons"] = comparisons(complete, L, models, rng)
    md = to_markdown(res, models) + comparisons_md(res["comparisons"])
    (OUT / "summary.json").write_text(json.dumps(res, indent=1))
    (OUT / "summary.md").write_text(md)
    print(md)


# Added 06 Dec before the GRU results were in, after review: the pooled rule can pass on Oct-Nov alone, and the
# live model is a weak baseline. Every model is compared with every stronger baseline, for all months, Oct-Nov and
# Dec-Apr separately. For the dl_train models the configuration was selected on 2024-25, so their season count is
# also given without 2024-25 (rule then needs 3 of 4).
BASELINES = ["main_w4", "main_w12", "logreg_w12"]
DL_SELECTED = {"hf_w12_pr_wide", "both_w12_pr_wide"}


def comparisons(complete, L, models, rng):
    month = pd.to_datetime(complete.date).dt.month.to_numpy()
    periods = {"all": np.ones(len(complete), bool), "Oct-Nov": np.isin(month, [10, 11]), "Dec-Apr": np.isin(month, [12, 1, 2, 3, 4])}
    out = []
    for base in [b for b in BASELINES if b in models]:
        for m in models:
            if m == base:
                continue
            for pname, pm in periods.items():
                d = (L[base] - L[m])[pm]
                ss = complete.season.to_numpy()[pm]
                seasons = sorted(set(ss))
                per = {x: float(d[ss == x].mean()) for x in seasons}
                lo, hi = boot_ci(d, complete.date.to_numpy()[pm], rng)
                pos = sum(v > 0 for v in per.values())
                clean = {x: v for x, v in per.items() if not (m in DL_SELECTED and x == "2024-25")}
                pos_c = sum(v > 0 for v in clean.values())
                need = 4 if len(clean) == 5 else 3
                out.append({"model": m, "baseline": base, "period": pname, "n": int(pm.sum()), "gain": float(d.mean()),
                            "ci95": [lo, hi], "by_season": per, "seasons_positive": pos,
                            "seasons_positive_clean": f"{pos_c}/{len(clean)}",
                            "passes_rule": bool(lo > 0 and pos_c >= need and len(seasons) == 5)})
    return out


def comparisons_md(rows):
    out = ["", "Every model against every baseline, by period (gain = baseline minus model, positive = model better; "
           "seasons counted without 2024-25 for the dl_train models):", "",
           "| model | baseline | period | n | gain | interval | seasons > 0 | passes |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r['model']} | {r['baseline']} | {r['period']} | {r['n']} | {r['gain']:+.4f} | "
                   f"{r['ci95'][0]:+.4f} to {r['ci95'][1]:+.4f} | {r['seasons_positive_clean']} | {'yes' if r['passes_rule'] else 'no'} |")
    return "\n".join(out) + "\n"


def to_markdown(res, models):
    s = res["seasons"]
    out = [f"Walk-forward, test games common to all models: {res['n_games']} ({', '.join(s)}). Baseline {BASE}.", ""]
    out.append("| model | pooled | " + " | ".join(s) + " |")
    out.append("|---|---|" + "---|" * len(s))
    for m in models:
        r = res["models"][m]
        out.append(f"| {m} | {r['log_loss_pooled']:.4f} | " + " | ".join(f"{r['log_loss_by_season'][x]:.4f}" for x in s) + " |")
    out += ["", f"Gain over {BASE} (baseline minus model, positive = better), 95 % interval by resampling game days:", ""]
    out.append("| model | pooled gain | interval | seasons > 0 | " + " | ".join(s) + " | passes rule |")
    out.append("|---|---|---|---|" + "---|" * len(s) + "---|")
    for m in models:
        v = res["models"][m].get("vs_base")
        if v:
            out.append(f"| {m} | {v['gain_pooled']:+.4f} | {v['ci95'][0]:+.4f} to {v['ci95'][1]:+.4f} | {v['seasons_positive']}/{v['n_seasons']} | "
                       + " | ".join(f"{v['gain_by_season'][x]:+.4f}" for x in s) + f" | {'yes' if v['passes_rule'] else 'no'} |")
    out += ["", "Log loss by month, pooled over folds:", "", "| month | n | " + " | ".join(models) + " |", "|---|---|" + "---|" * len(models)]
    for k, r in res["by_month"].items():
        out.append(f"| {k} | {r['n']} | " + " | ".join(f"{r[m]:.4f}" for m in models) + " |")
    mk = res["market"]
    if mk:
        out += ["", f"Gap to the market (model log loss minus market, positive = worse than the market), {mk['n']} games, sources {mk['sources']}:", "",
                "| group | n | market | " + " | ".join(models) + " |", "|---|---|---|" + "---|" * len(models)]
        for gname, r in mk["groups"].items():
            out.append(f"| {gname} | {r['n']} | {r['market']:.4f} | " + " | ".join(f"{r[m]:+.4f} ({r[m + '_se']:.4f})" for m in models) + " |")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    main()
