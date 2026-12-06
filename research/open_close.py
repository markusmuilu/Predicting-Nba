"""
Opening vs closing line (career round 2, item d): how much of the model's gap to the close is information that
arrives after the opening line? ESPN open and close moneylines (research/espn_odds_fetch.py), first sportsbook that
has both, de-vigged. Per game: log loss of the best model, the opening and the closing price; by period.
If the model is near the opening price but the close runs away, the gap is late information; if the model trails
the opening too, it is model error. Also the closing line value of the model: does the line move toward the model?
"""
import json

import numpy as np
import pandas as pd

from research.config import RAW_DIR
from research.walkforward_report import ll, wide_table

ABBR = {"GS": "GSW", "NO": "NOP", "NY": "NYK", "SA": "SAS", "UTAH": "UTA", "WSH": "WAS", "PHO": "PHX", "BKN": "BKN"}


def am(x):
    x = float(str(x).replace("+", ""))
    return -x / (-x + 100) if x < 0 else 100 / (x + 100)


def load():
    rows = []
    for f in sorted((RAW_DIR / "espn_odds").glob("*.json")):
        for e in json.loads(f.read_text()):
            for b in e["books"]:
                h, a = b["home"], b["away"]
                if h.get("open") and a.get("open") and (h.get("close") or h.get("current")) and (a.get("close") or a.get("current")):
                    try:
                        po = am(h["open"]) / (am(h["open"]) + am(a["open"]))
                        pc = am(h.get("close") or h["current"]) / (am(h.get("close") or h["current"]) + am(a.get("close") or a["current"]))
                    except (ValueError, ZeroDivisionError):
                        continue
                    rows.append({"date_utc": e["date"], "home": ABBR.get(e["home"], e["home"]), "away": ABBR.get(e["away"], e["away"]),
                                 "book": b["provider"], "p_open": po, "p_close": pc})
                    break
    d = pd.DataFrame(rows)
    # ESPN dates are UTC; US evening games fall on the next UTC day. Local date = UTC minus 6 hours.
    d["date"] = (pd.to_datetime(d.date_utc) - pd.Timedelta(hours=6)).dt.strftime("%Y-%m-%d")
    return d


def main(M="both_w12_pr_wide_avail2"):
    o = load()
    W = wide_table().reset_index()
    x = W.merge(o, on=["date", "home", "away"], how="inner").dropna(subset=[M])
    print(f"{len(o)} ESPN games with open and close; matched to test predictions: {len(x)}; books: {x.book.value_counts().head(4).to_dict()}")
    y = x.home_win.to_numpy()
    lm, lo, lc = ll(y, x[M].to_numpy()), ll(y, x.p_open.to_numpy()), ll(y, x.p_close.to_numpy())
    d = pd.to_datetime(x.date)
    last = x.groupby("season").date.transform("max")
    dl = (pd.to_datetime(last) - d).dt.days
    lg = lambda p: np.log(p / (1 - p))
    mv = lg(x.p_close) - lg(x.p_open)
    toward = np.sign(lg(x[M]) - lg(x.p_open))
    print("| segment | n | open LL | close LL | model LL | model - open | model - close | open - close | mean abs move (logit) | line moves toward model |\n|---|---|---|---|---|---|---|---|---|---|")
    for lab, s in [("all", dl >= 0), ("Oct-Nov", d.dt.month.isin([10, 11])), ("Dec-Feb", d.dt.month.isin([12, 1, 2])), ("Mar-Apr", d.dt.month.isin([3, 4])),
                   ("last 14 days", dl <= 13), ("excl last 7 days", dl > 6)] + [(s_, x.season == s_) for s_ in sorted(x.season.unique())]:
        s = s.to_numpy()
        n = s.sum()
        if n < 30:
            continue
        f = lambda v: f"{v[s].mean():+.4f} ({v[s].std() / np.sqrt(n):.4f})"
        tw = (np.sign(mv) == toward)[s & (mv.abs() > 0.02).to_numpy() & (toward != 0).to_numpy()].mean()
        print(f"| {lab} | {n} | {lo[s].mean():.4f} | {lc[s].mean():.4f} | {lm[s].mean():.4f} | {f(lm - lo)} | {f(lm - lc)} | {f(lo - lc)} | {mv.abs()[s].mean():.3f} | {tw:.1%} |")


if __name__ == "__main__":
    import sys
    main(*sys.argv[1:])
