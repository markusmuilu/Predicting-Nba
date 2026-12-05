"""
Segment analysis of the live 2026-27 predictions against the market (Pinnacle de-vigged), from the
portfolio JSON (data/live/nba-season.json). For each segment: games, log loss of the main player model
(pm), the regression shadow (ps) and the market, and the gap main minus market with its standard error
(paired per game). Segments: month, back-to-back (either team), favourite strength by market, number of
listed-Out players and Out players who averaged 28+ minutes in 2025-26 ("starters out"), and teams in the
bottom five of the live standings at game time ("tanking" proxy).
"""
import json, sys
import numpy as np, pandas as pd
from research.config import ROOT, RAW_DIR

def ll(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return -(y * np.log(p) + (1 - y) * np.log(1 - p))

def main():
    d = json.loads((ROOT / "data/live/nba-season.json").read_text())
    g = pd.DataFrame(d["live"]["games"])
    g = g[(g.r == "final") & g.hw.notna() & g.oh.notna() & g.oa.notna()].copy()
    ih, ia = 1 / g.oh, 1 / g.oa
    g["pmk"] = ih / (ih + ia)
    y = g.hw.to_numpy(float)
    for c in ("pm", "ps", "pmk"):
        g["L_" + c] = ll(y, g[c].to_numpy(float))
    g["gap"] = g.L_pm - g.L_pmk
    g["month"] = pd.to_datetime(g.d).dt.strftime("%m-%b")
    # back-to-back from the full schedule in the file
    allg = pd.DataFrame(d["live"]["games"])
    long = pd.concat([allg[["d", "h"]].rename(columns={"h": "tm"}), allg[["d", "a"]].rename(columns={"a": "tm"})])
    long["d"] = pd.to_datetime(long.d); long = long.sort_values(["tm", "d"])
    long["rest"] = long.groupby("tm").d.diff().dt.days
    rest = long.set_index(["d", "tm"]).rest
    dd = pd.to_datetime(g.d)
    g["b2b_h"] = [rest.get((a, b), np.nan) == 1 for a, b in zip(dd, g.h)]
    g["b2b_a"] = [rest.get((a, b), np.nan) == 1 for a, b in zip(dd, g.a)]
    # Out players and starters out (28+ min average last season)
    p = pd.read_csv(RAW_DIR / "nba_gamelog_P_2025-26.csv")
    mins = p.groupby("PLAYER_NAME").MIN.mean()
    starters = set(mins[mins >= 28].index)
    norm = lambda s: str(s).lower().replace(".", "").strip()
    st = {norm(n) for n in starters}
    def outs(x):
        names = [n if isinstance(n, str) else (n.get("name") if isinstance(n, dict) else str(n)) for side in x for n in side]
        return len(names), sum(norm(n) in st for n in names)
    o = g.xo.map(outs)
    g["n_out"], g["n_star_out"] = [a for a, _ in o], [b for _, b in o]
    # standings at game time
    g = g.sort_values("t")
    wins, games = {}, {}
    bottom = []
    for r in g.itertuples():
        pct = {t: wins.get(t, 0) / games[t] for t in games if games[t] >= 5}
        worst = set(sorted(pct, key=pct.get)[:5]) if len(pct) >= 20 else set()
        bottom.append(r.h in worst or r.a in worst)
        for t, w in ((r.h, r.hw), (r.a, 1 - r.hw)):
            wins[t] = wins.get(t, 0) + w; games[t] = games.get(t, 0) + 1
    g["tank"] = bottom
    fav = np.maximum(g.pmk, 1 - g.pmk)
    seg = {"all": np.ones(len(g), bool)}
    for m in sorted(g.month.unique()): seg[f"month {m}"] = (g.month == m).to_numpy()
    seg["b2b either"] = (g.b2b_h | g.b2b_a).to_numpy(); seg["no b2b"] = ~seg["b2b either"]
    seg["market fav < 0.60"] = (fav < 0.60).to_numpy(); seg["fav 0.60-0.75"] = ((fav >= 0.6) & (fav < 0.75)).to_numpy(); seg["fav >= 0.75"] = (fav >= 0.75).to_numpy()
    seg["0-1 listed out"] = (g.n_out <= 1).to_numpy(); seg["2-3 out"] = g.n_out.between(2, 3).to_numpy(); seg["4+ out"] = (g.n_out >= 4).to_numpy()
    seg["starter (28+ min) out"] = (g.n_star_out >= 1).to_numpy(); seg["no starter out"] = (g.n_star_out == 0).to_numpy()
    seg["bottom-5 team plays"] = g.tank.to_numpy()
    rows = []
    for k, m in seg.items():
        s = g[m]
        if len(s) < 10: continue
        rows.append({"segment": k, "n": len(s), "main": s.L_pm.mean(), "shadow": s.L_ps.mean(), "market": s.L_pmk.mean(),
                     "gap main-mkt": s.gap.mean(), "se": s.gap.std(ddof=1) / np.sqrt(len(s)),
                     "pick agree %": 100 * ((s.pm > .5) == (s.pmk > .5)).mean()})
    out = pd.DataFrame(rows)
    print(f"Live 2026-27 priced final games: {len(g)} ({g.d.min()} to {g.d.max()}); starters list from 2025-26 logs: {len(starters)} players")
    print(out.to_markdown(index=False, floatfmt=".4f"))
    g.drop(columns=["xo"]).to_csv(ROOT / "research/segments/live_games_segmented.csv", index=False)

if __name__ == "__main__":
    main()
