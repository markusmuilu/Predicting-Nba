"""
Shadow model evaluation: shadow predictions (data/shadow/predictions.jsonl) against the market at the same moment
and at the close, plus the live models for the same games.

Prices: the ESPN odds logger (~/.local/share/nba-espn-odds), DraftKings when present, else the first book with prices,
de-vigged proportionally. "T-60" = the snapshot taken at T-60, the moment whose official injury report the shadow uses
(the shadow predicts at about T-50, so this comparison is timing-fair or slightly favours the market); "open" and
"close" = the book's own open and close fields.
Results and the live models' predictions (pm player model, ps regression; the final pre-game prediction) come from the
public season file the portfolio reads.
Run: python -m research.shadow_eval
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "data/shadow/predictions.jsonl"
ODDS = Path.home() / ".local/share/nba-espn-odds"
SEASON = "https://predicting-nba.fly.dev/portfolio/nba-season.json"
ABBR = {"GS": "GSW", "NO": "NOP", "NY": "NYK", "SA": "SAS", "UTAH": "UTA", "WSH": "WAS", "PHO": "PHX"}


def am(x):
    x = float(str(x).replace("+", ""))
    return -x / (-x + 100) if x < 0 else 100 / (x + 100)


def fair(h, a):
    try:
        ph, pa = am(h), am(a)
        return ph / (ph + pa)
    except (TypeError, ValueError, ZeroDivisionError):
        return np.nan


def book(books):
    for b in sorted(books, key=lambda b: b.get("provider") != "DraftKings"):
        if b["home"].get("current") or b["home"].get("close"):
            return b
    return None


def prices():
    rows = {}
    for f in sorted(ODDS.glob("*.jsonl")):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            b = book(r["books"])
            if not b:
                continue
            d = rows.setdefault(r["id"], {})
            if "T-60" in r["cutoffs"]:
                d["p_t60"] = fair(b["home"]["current"], b["away"]["current"])
                if r.get("bpi_home") is not None:
                    d["espn_bpi"] = r["bpi_home"]
            if b["home"].get("open"):
                d["p_open"] = fair(b["home"]["open"], b["away"]["open"])
            if "T+180" in r["cutoffs"]:
                d["p_close"] = fair(b["home"].get("close") or b["home"]["current"], b["away"].get("close") or b["away"]["current"])
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("espn_id").reset_index()


def ll(y, p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def main():
    if not LOG.exists():
        print("no shadow predictions yet")
        return
    sh = pd.DataFrame([json.loads(l) for l in LOG.read_text().splitlines()])
    sh = sh.sort_values("made_utc").drop_duplicates(["espn_id", "model"], keep="first")
    wide = sh.pivot(index=["espn_id", "date", "home", "away"], columns="model", values="p_home").reset_index()
    live = pd.DataFrame(requests.get(SEASON, timeout=30).json()["live"]["games"])
    live = live.rename(columns={"d": "date", "h": "home", "a": "away", "hw": "home_win"})[["date", "home", "away", "home_win", "pm", "ps"]]
    x = wide.merge(live, on=["date", "home", "away"], how="left").merge(prices(), on="espn_id", how="left")
    x = x[x.home_win.notna()].copy()
    if x.empty:
        print(f"{len(wide)} games predicted, none finished yet")
        return
    y = x.home_win.astype(float).to_numpy()
    models = [m for m in ("avg_prior", "hf_prior", "gru_prior", "hf_avail2", "gru_avail2", "pm", "ps", "espn_bpi", "p_open") if m in x]
    print(f"{len(x)} finished games with a shadow prediction, {x.date.min()} to {x.date.max()}")
    print("| model | n | log loss | market T-60 | open | close | model - T-60 | model - close | line moves toward model (T-60 to close) |")
    print("|---|---|---|---|---|---|---|---|---|")
    lg = lambda p: np.log(p / (1 - p))
    for m in models:
        s = x[m].notna() & x.p_t60.notna() & x.p_close.notna()
        if s.sum() == 0:
            continue
        z = x[s]
        yy = z.home_win.astype(float).to_numpy()
        lm, lt, lc = ll(yy, z[m]), ll(yy, z.p_t60), ll(yy, z.p_close)
        lo = ll(yy, z.p_open).mean() if z.p_open.notna().all() else np.nan
        se = lambda v: v.std() / np.sqrt(len(v))
        mv = lg(z.p_close) - lg(z.p_t60)
        tw = np.sign(lg(z[m]) - lg(z.p_t60))
        k = mv.abs() > 0.02
        toward = (np.sign(mv[k]) == tw[k]).mean() if k.sum() else np.nan
        print(f"| {m} | {s.sum()} | {lm.mean():.4f} | {lt.mean():.4f} | {lo:.4f} | {lc.mean():.4f} | {(lm - lt).mean():+.4f} ({se(lm - lt):.4f}) | "
              f"{(lm - lc).mean():+.4f} ({se(lm - lc):.4f}) | {toward:.0%} of {k.sum()} |")


if __name__ == "__main__":
    main()
