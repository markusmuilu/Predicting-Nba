"""
Shadow model evaluation: shadow predictions (data/shadow/predictions.jsonl) against the market at the same moment
and at the close, plus the live models for the same games.

Prices: Pinnacle from the Odds API early snapshots (sharpest book), Veikkaus and DraftKings from the ESPN odds logger (~/.local/share/nba-espn-odds), DraftKings when present, else the first book with prices,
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


def snapshots():
    """One row per logger snapshot: game, time taken, the price then, the book's open and close, ESPN BPI."""
    rows = []
    for f in sorted(ODDS.glob("20*.jsonl")):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            b = book(r["books"])
            if not b:
                continue
            h, a = b["home"], b["away"]
            rows.append({"espn_id": r["id"], "taken": pd.Timestamp(r["taken_utc"]), "cutoffs": ",".join(r["cutoffs"]),
                         "p_now": fair(h.get("current"), a.get("current")), "p_open": fair(h.get("open"), a.get("open")),
                         "p_close": fair(h.get("close"), a.get("close")) if "T+180" in r["cutoffs"] else np.nan,
                         "bpi": r.get("bpi_home"), "p_vk": vk_fair(r.get("veikkaus") or {})})
    return pd.DataFrame(rows)


def vk_fair(v):
    try:
        return (1 / v["home"]) / (1 / v["home"] + 1 / v["away"])
    except (KeyError, TypeError, ZeroDivisionError):
        return np.nan


EARLY = Path.home() / ".local/share/nba-odds-early/snapshots"


def pinnacle():
    """Pinnacle's price in the box's Odds API early snapshots (10:05 and 22:05 Helsinki): taken, tip, home nickname, fair p."""
    import gzip
    rows = []
    for f in sorted(EARLY.glob("*.json.gz")):
        d = json.loads(gzip.decompress(f.read_bytes()))
        for g in d.get("games", []):
            for b in g.get("bookmakers", []):
                if b["key"] != "pinnacle":
                    continue
                pr = {o["name"]: o["price"] for m in b["markets"] if m["key"] == "h2h" for o in m["outcomes"]}
                if g["home_team"] in pr and g["away_team"] in pr:
                    ih, ia = 1 / pr[g["home_team"]], 1 / pr[g["away_team"]]
                    rows.append({"taken": pd.Timestamp(d["fetched_at"]), "tip": pd.Timestamp(g["commence_time"]),
                                 "nick": g["home_team"].split()[-1].lower(), "p_pin": ih / (ih + ia)})
    return pd.DataFrame(rows)


def ll(y, p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def build():
    """(all shadow predictions with the market price then, the finished subset with results). None if no log yet."""
    if not LOG.exists():
        return None, None
    sh = pd.DataFrame([json.loads(l) for l in LOG.read_text().splitlines()])
    if "stage" not in sh:
        sh["stage"] = "T-60"
    sh = sh.sort_values("made_utc").drop_duplicates(["espn_id", "model", "stage"], keep="first")
    sh["made"] = pd.to_datetime(sh.made_utc)
    live = pd.DataFrame(requests.get(SEASON, timeout=30).json()["live"]["games"])
    live = live.rename(columns={"d": "date", "h": "home", "a": "away", "hw": "home_win"})[["date", "home", "away", "home_win", "pm", "ps"]]
    sn = snapshots()
    close = sn.dropna(subset=["p_close"]).groupby("espn_id").p_close.last()
    opn = sn.dropna(subset=["p_open"]).groupby("espn_id").p_open.first()
    # the market price when the prediction was made: the latest snapshot taken at most 5 minutes after it
    from nba_api.stats.static import teams
    nick = {t["abbreviation"]: t["nickname"].split()[-1].lower() for t in teams.get_teams()}
    pin = pinnacle()

    def then(r):
        g = sn[(sn.espn_id == r.espn_id) & (sn.taken <= r.made + pd.Timedelta(minutes=5))]
        if g.p_now.isna().all() and r.stage == "early":
            # no price logged yet at the morning run (the logger's first pre-game cutoff came later): take the next price
            # within 4 hours; it knows a little more than the model did, so this favours the market
            g = sn[(sn.espn_id == r.espn_id) & (sn.taken > r.made) & (sn.taken <= r.made + pd.Timedelta(hours=4))].head(1)
        last = lambda c: g[c].dropna().iloc[-1] if g[c].notna().any() else np.nan
        pp = np.nan
        if len(pin):
            tip = pd.Timestamp(r.tip_utc)
            q = pin[(pin.nick == nick.get(r.home)) & ((pin.tip - tip).abs() < pd.Timedelta(hours=3)) & (pin.taken <= r.made + pd.Timedelta(minutes=5))]
            pp = q.p_pin.iloc[-1] if len(q) else np.nan
        return pd.Series({"p_then": last("p_now"), "bpi_then": last("bpi"), "vk_then": last("p_vk"), "pin_then": pp})
    sh = pd.concat([sh.reset_index(drop=True), sh.reset_index(drop=True).apply(then, axis=1)], axis=1)
    sh["p_close"], sh["p_open"] = sh.espn_id.map(close), sh.espn_id.map(opn)
    x = sh.merge(live, on=["date", "home", "away"], how="left")
    return sh, x[x.home_win.notna() & x.p_then.notna() & x.p_close.notna()].copy()


def main():
    sh, x = build()
    if sh is None:
        print("no shadow predictions yet")
        return
    if x.empty:
        print(f"{sh.espn_id.nunique()} games predicted, none finished with prices yet")
        return
    print(f"{x.espn_id.nunique()} finished games, {x.date.min()} to {x.date.max()}. Market 'then' = the book's price when the prediction was made.")
    print("| stage | model | n | log loss | DraftKings then | Pinnacle then* | Veikkaus then | open | close | ESPN BPI | model - then | model - close | line moves toward model |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    lg = lambda p: np.log(p / (1 - p))
    order = ["avg_prior", "gru_prior", "hf_prior", "gru_avail2", "hf_avail2"]
    for stage in ["early", "T-180", "T-60", "late"]:
        for m in order:
            z = x[(x.stage == stage) & (x.model == m)]
            if z.empty:
                continue
            y = z.home_win.astype(float).to_numpy()
            lm, lt, lc = ll(y, z.p_home), ll(y, z.p_then), ll(y, z.p_close)
            lo = ll(y, z.p_open).mean() if z.p_open.notna().all() else np.nan
            lb = ll(y, z.bpi_then).mean() if z.bpi_then.notna().all() else np.nan
            lpin = ll(y, z.pin_then).mean() if z.pin_then.notna().all() else np.nan
            lvk = ll(y, z.vk_then).mean() if z.vk_then.notna().all() else np.nan
            se = lambda v: v.std() / np.sqrt(len(v)) if len(v) > 1 else np.nan
            mv = lg(z.p_close) - lg(z.p_then)
            tw = np.sign(lg(z.p_home) - lg(z.p_then))
            k = (mv.abs() > 0.02).to_numpy()
            toward = (np.sign(mv[k]) == tw[k]).mean() if k.sum() else np.nan
            print(f"| {stage} | {m} | {len(z)} | {lm.mean():.4f} | {lt.mean():.4f} | {lpin:.4f} | {lvk:.4f} | {lo:.4f} | {lc.mean():.4f} | {lb:.4f} | "
                  f"{(lm - lt).mean():+.4f} ({se(lm - lt):.4f}) | {(lm - lc).mean():+.4f} ({se(lm - lc):.4f}) | {toward:.0%} of {k.sum()} |")
    print("*Pinnacle comes from the Odds API snapshots at 10:05 and 22:05 Helsinki: the latest one before the prediction, so it is "
          "older than the DraftKings price for the later stages. A column is blank (nan) until every game in the row has that price.")
    # live models for the same games (their final pre-game prediction), against the T-60 stage's market price
    z = x[(x.stage == "T-60") & (x.model == "avg_prior")]
    for m in ("pm", "ps"):
        zz = z[z[m].notna()]
        if len(zz):
            y = zz.home_win.astype(float).to_numpy()
            print(f"| live | {m} | {len(zz)} | {ll(y, zz[m]).mean():.4f} | {ll(y, zz.p_then).mean():.4f} | | | | {ll(y, zz.p_close).mean():.4f} | | "
                  f"{(ll(y, zz[m]) - ll(y, zz.p_then)).mean():+.4f} | {(ll(y, zz[m]) - ll(y, zz.p_close)).mean():+.4f} | |")


if __name__ == "__main__":
    main()
