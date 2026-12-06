"""
Paper backtest against the ESPN opening moneyline WITH its margin (6 Dec, Markus asked whether being level with the
opening line could already make money). Flat 1-unit bets on the side whose model expected value at the real opening
odds exceeds a threshold. Two models:
  both_w12_pr_wide   no injury report: roughly timing-fair against an opening line posted 12-24 h before tip
  avg_plsel          the best model, uses the T-60 report: NOT available when the opening line is posted, so an
                     upper bound only
Also: does a blend of model and opening line beat the opening line alone (the real test of information the market
lacks)? Seasons 2023-24 and 2025-26 (ESPN open lines), interval = game bootstrap.
"""
import json

import numpy as np
import pandas as pd

from research.config import RAW_DIR
from research.open_close import ABBR, am
from research.walkforward_report import ll, wide_table


def dec(x):
    x = float(str(x).replace("+", ""))
    return 1 + (x / 100 if x > 0 else 100 / -x)


def load_raw():
    rows = []
    for f in sorted((RAW_DIR / "espn_odds").glob("*.json")):
        for e in json.loads(f.read_text()):
            for b in e["books"]:
                h, a = b["home"], b["away"]
                if h.get("open") and a.get("open"):
                    try:
                        rows.append({"date": (pd.Timestamp(e["date"]) - pd.Timedelta(hours=6)).strftime("%Y-%m-%d"),
                                     "home": ABBR.get(e["home"], e["home"]), "away": ABBR.get(e["away"], e["away"]),
                                     "dh": dec(h["open"]), "da": dec(a["open"]), "ph": am(h["open"]), "pa": am(a["open"])})
                    except (ValueError, ZeroDivisionError):
                        pass
                    break
    return pd.DataFrame(rows)


def main():
    o = load_raw()
    o["fair"] = o.ph / (o.ph + o.pa)
    W = wide_table().reset_index()
    x = W.merge(o, on=["date", "home", "away"]).dropna(subset=["avg_plsel", "both_w12_pr_wide"])
    y = x.home_win.to_numpy()
    print(f"{len(x)} games; mean opening margin {(x.ph + x.pa - 1).mean():.1%}")
    lg = lambda p: np.log(p / (1 - p))
    rng = np.random.default_rng(0)
    for m in ("both_w12_pr_wide", "avg_plsel"):
        p = x[m].to_numpy()
        # blend: logistic regression of the outcome on both logits, fitted on 2023-24, scored on 2025-26 (and reverse)
        from sklearn.linear_model import LogisticRegression
        gain = []
        for tr, te in (("2023-24", "2025-26"), ("2025-26", "2023-24")):
            a, b = (x.season == tr).to_numpy(), (x.season == te).to_numpy()
            X = np.c_[lg(x.fair), lg(p)]
            lr = LogisticRegression(C=1e6).fit(X[a], y[a])
            pb = lr.predict_proba(X[b])[:, 1]
            gain.append((ll(y[b], x.fair.to_numpy()[b]) - ll(y[b], pb)))
            print(f"  {m}: blend fitted on {tr}, weights open {lr.coef_[0][0]:.2f} model {lr.coef_[0][1]:.2f}")
        g = np.concatenate(gain)
        bs = [rng.choice(g, len(g)).mean() for _ in range(2000)]
        print(f"  {m}: blend vs opening line alone, out of sample: {g.mean():+.4f} ({np.percentile(bs, 2.5):+.4f} to {np.percentile(bs, 97.5):+.4f})")
        print(f"  | threshold (EV) | bets | ROI | interval | win % |")
        for th in (0.0, 0.03, 0.05, 0.10):
            evh, eva = p * x.dh - 1, (1 - p) * x.da - 1
            bet_h, bet_a = (evh > th) & (evh >= eva), (eva > th) & (eva > evh)
            pnl = np.where(bet_h, np.where(y == 1, x.dh - 1, -1), 0) + np.where(bet_a, np.where(y == 0, x.da - 1, -1), 0)
            k = (bet_h | bet_a).to_numpy()
            r = pnl[k]
            bs = [rng.choice(r, len(r)).mean() for _ in range(2000)]
            print(f"  | {th:.0%} | {k.sum()} | {r.mean():+.1%} | {np.percentile(bs, 2.5):+.1%} to {np.percentile(bs, 97.5):+.1%} | {(r > 0).mean():.0%} |")


if __name__ == "__main__":
    main()
