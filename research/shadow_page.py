"""
Private preview page for the shadow model: a scoreboard of the shadow against the market price at the same moment, and
each game's predictions by stage. Writes data/shadow/site/index.html, served tailnet-only (not public).
Run: python -m research.shadow_page
"""
import html
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from research.shadow_eval import ROOT, build, ll

OUT = ROOT / "data/shadow/site/index.html"
STAGES = [("early", "Morning"), ("T-180", "T-3 h"), ("T-60", "T-60 min"), ("late", "T-15 min")]
MAIN = "avg_prior"
GOAL = 300  # games before any public verdict, fixed in advance

CSS = """
body{font:15px/1.5 system-ui,sans-serif;max-width:980px;margin:2rem auto;padding:0 1rem;color:#1d1d1f;background:#fafaf8}
h1{font-size:1.5rem;margin-bottom:.2rem} h2{font-size:1.1rem;margin-top:2rem}
.sub{color:#666;margin-top:0} .note{color:#666;font-size:.88rem}
.banner{background:#fff4d6;border:1px solid #e8d48a;padding:.5rem .8rem;border-radius:6px;font-size:.9rem}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:.9rem}
th,td{padding:.35rem .5rem;border-bottom:1px solid #e5e5e0;text-align:right} th{color:#555;font-weight:600}
td:first-child,th:first-child{text-align:left}
.good{color:#1a7f37} .bad{color:#b42318} .muted{color:#999}
.bar{height:8px;background:#e5e5e0;border-radius:4px;overflow:hidden;margin:.3rem 0 1rem}
.bar div{height:100%;background:#4a6fa5}
@media (prefers-color-scheme:dark){body{background:#151515;color:#e8e8e8}th{color:#aaa}th,td{border-color:#333}
.banner{background:#3a3115;border-color:#6b5a1f}.note,.sub{color:#999}.bar{background:#333}}
"""


def pct(p):
    return "" if pd.isna(p) else f"{100 * p:.0f}%"


def diff(v):
    if pd.isna(v):
        return '<span class="muted">-</span>'
    return f'<span class="{"good" if v < 0 else "bad"}">{v:+.4f}</span>'


def scoreboard(x):
    if x is None or x.empty:
        return '<p class="note">No finished games with prices yet. The first results come in the morning after the first night.</p>'
    rows = []
    for st, name in STAGES:
        z = x[(x.stage == st) & (x.model == MAIN)]
        if z.empty:
            continue
        y = z.home_win.astype(float).to_numpy()
        lm, lt, lc = ll(y, z.p_home), ll(y, z.p_then), ll(y, z.p_close)
        d = lm - lt
        se = d.std() / np.sqrt(len(d)) if len(d) > 1 else np.nan
        hit = ((z.p_home > .5) == (y == 1)).mean()
        rows.append(f"<tr><td>{name}</td><td>{len(z)}</td><td>{lm.mean():.4f}</td><td>{lt.mean():.4f}</td>"
                    f"<td>{diff(d.mean())} <span class='muted'>&plusmn;{se:.4f}</span></td><td>{lc.mean():.4f}</td>"
                    f"<td>{diff((lm - lc).mean())}</td><td>{hit:.0%}</td></tr>")
    return ("<table><tr><th>Stage</th><th>Games</th><th>Model log loss</th><th>Market then</th><th>Model - market then</th>"
            "<th>Close</th><th>Model - close</th><th>Picked winner</th></tr>" + "".join(rows) + "</table>"
            "<p class='note'>Lower log loss is better. Negative difference (green) = the model beat the market. "
            "&plusmn; is one standard error; under about 2 standard errors the gap is noise.</p>")


def svg_line(xs, ys, lo, hi, w=900, h=220, pad=36, zero=True, xlab="", ylab=""):
    """Small inline SVG: a line with a shaded band, optional zero line. xs, ys, lo, hi are equal-length sequences."""
    allv = list(lo) + list(hi) + ([0] if zero else [])
    y0, y1 = min(allv), max(allv)
    y0, y1 = (y0 - .01, y1 + .01) if y1 - y0 < 1e-9 else (y0, y1)
    x0, x1 = min(xs), max(xs) if max(xs) > min(xs) else min(xs) + 1
    X = lambda v: pad + (v - x0) / (x1 - x0) * (w - 2 * pad)
    Y = lambda v: h - pad - (v - y0) / (y1 - y0) * (h - 2 * pad)
    band = " ".join(f"{X(a):.1f},{Y(b):.1f}" for a, b in zip(xs, hi)) + " " + \
        " ".join(f"{X(a):.1f},{Y(b):.1f}" for a, b in zip(reversed(xs), reversed(list(lo))))
    line = " ".join(f"{X(a):.1f},{Y(b):.1f}" for a, b in zip(xs, ys))
    z = f'<line x1="{pad}" x2="{w - pad}" y1="{Y(0):.1f}" y2="{Y(0):.1f}" stroke="#999" stroke-dasharray="4 3"/>' if zero else ""
    return (f'<svg viewBox="0 0 {w} {h}" width="100%" role="img"><polygon points="{band}" fill="#4a6fa5" opacity=".18"/>{z}'
            f'<polyline points="{line}" fill="none" stroke="#4a6fa5" stroke-width="2"/>'
            f'<text x="{pad}" y="14" font-size="12" fill="#888">{ylab}</text>'
            f'<text x="{w - pad}" y="{h - 6}" font-size="12" fill="#888" text-anchor="end">{xlab}</text>'
            f'<text x="4" y="{Y(y1) + 4:.1f}" font-size="11" fill="#888">{y1:+.3f}</text>'
            f'<text x="4" y="{Y(y0) + 4:.1f}" font-size="11" fill="#888">{y0:+.3f}</text></svg>')


def running(x, stage="T-60"):
    """Cumulative mean of (model - market then) log loss over games in tip order, with a 2 SE band."""
    z = x[(x.stage == stage) & (x.model == MAIN)].sort_values("tip_utc")
    if len(z) < 10:
        return f'<p class="note">The running chart appears after 10 finished games ({len(z)} so far).</p>'
    y = z.home_win.astype(float).to_numpy()
    d = ll(y, z.p_home) - ll(y, z.p_then)
    n = np.arange(1, len(d) + 1)
    m = np.cumsum(d) / n
    sd = np.array([d[:k].std() if k > 1 else 0 for k in n])
    se = sd / np.sqrt(n)
    return (svg_line(n, m, m - 2 * se, m + 2 * se, xlab="games", ylab="model - market log loss, T-60 (below 0 = model better), band 2 SE")
            + '<p class="note">Running mean over all finished games so far. While the band covers 0, the two are statistically level.</p>')


def calibration(x, stage="T-60", min_games=150):
    z = x[(x.stage == stage) & (x.model == MAIN)]
    if len(z) < min_games:
        return f'<p class="note">The calibration plot appears after {min_games} finished games ({len(z)} so far).</p>'
    b = pd.cut(z.p_home, np.linspace(0, 1, 11))
    g = z.assign(y=z.home_win.astype(float)).groupby(b, observed=True).agg(p=("p_home", "mean"), y=("y", "mean"), n=("y", "size"))
    g = g[g.n >= 5]
    se = np.sqrt(g.y * (1 - g.y) / g.n)
    w, h, pad = 360, 360, 36
    S = lambda v: pad + v * (w - 2 * pad)
    T = lambda v: h - pad - v * (h - 2 * pad)
    pts = "".join(f'<line x1="{S(p):.1f}" x2="{S(p):.1f}" y1="{T(max(0, y - 2 * e)):.1f}" y2="{T(min(1, y + 2 * e)):.1f}" stroke="#4a6fa5" opacity=".5"/>'
                  f'<circle cx="{S(p):.1f}" cy="{T(y):.1f}" r="4" fill="#4a6fa5"/>' for p, y, e in zip(g.p, g.y, se))
    return (f'<svg viewBox="0 0 {w} {h}" width="360" role="img"><line x1="{S(0)}" y1="{T(0)}" x2="{S(1)}" y2="{T(1)}" stroke="#999" stroke-dasharray="4 3"/>'
            f'{pts}<text x="{w / 2}" y="{h - 6}" font-size="12" fill="#888" text-anchor="middle">predicted home win %</text>'
            f'<text x="6" y="16" font-size="12" fill="#888">actual</text></svg>'
            '<p class="note">T-60 predictions in 10 bins (5+ games each), with 2 SE bars. On the diagonal = calibrated.</p>')


def games(sh):
    z = sh[sh.model == MAIN].copy()
    z["tip"] = pd.to_datetime(z.tip_utc)
    out = []
    for date in sorted(z.date.unique(), reverse=True)[:7]:
        d = z[z.date == date]
        rows = []
        for gid, g in sorted(d.groupby("espn_id"), key=lambda t: t[1].tip.iloc[0]):
            r0 = g.iloc[0]
            cells = []
            for st, _ in STAGES:
                s = g[g.stage == st]
                if s.empty:
                    cells.append('<td class="muted">-</td>')
                    continue
                s = s.iloc[0]
                m = "" if pd.isna(s.p_then) else f" <span class='muted'>/ {pct(s.p_then)}</span>"
                cells.append(f"<td>{pct(s.p_home)}{m}</td>")
            res = ""
            if "home_win" in g and g.home_win.notna().any():
                res = "home" if g.home_win.dropna().iloc[0] == 1 else "away"
            tip = r0.tip.tz_convert("Europe/Helsinki").strftime("%H:%M")
            rows.append(f"<tr><td>{html.escape(r0.away)} @ {html.escape(r0.home)} <span class='muted'>{tip}</span></td>"
                        + "".join(cells) + f"<td>{res}</td></tr>")
        out.append(f"<h3>{date}</h3><table><tr><th>Game (Helsinki tip)</th>"
                   + "".join(f"<th>{n}</th>" for _, n in STAGES) + "<th>Won</th></tr>" + "".join(rows) + "</table>")
    return "".join(out) + ("<p class='note'>Home win probability: model / market price at the same moment (margin removed).</p>")


def main():
    sh, x = build()
    if sh is None:
        return
    if x is not None and not x.empty:
        sh = sh.merge(x[["espn_id", "stage", "model", "home_win"]], on=["espn_id", "stage", "model"], how="left")
    n = 0 if x is None or x.empty else x[(x.model == MAIN) & (x.stage == "T-60")].espn_id.nunique()
    now = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M")
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Shadow model vs market</title><style>{CSS}</style></head><body>
<p class="banner">Private preview, tailnet only. Not published.</p>
<h1>Shadow model vs the market</h1>
<p class="sub">Every prediction is logged before tip-off and scored against the market price at the same moment. Updated {now}.</p>
<div class="note">Sample so far: {n} / {GOAL} games (the stopping point was fixed before the first result)</div>
<div class="bar"><div style="width:{min(100, 100 * n / GOAL):.1f}%"></div></div>
<h2>Scoreboard</h2>{scoreboard(x)}
<h2>Over time</h2>{running(x) if x is not None and not x.empty else running(sh.iloc[:0].assign(home_win=[], p_then=[]))}
<h2>Calibration</h2>{calibration(x) if x is not None and not x.empty else '<p class="note">After 150 finished games.</p>'}
<h2>Predictions</h2>{games(sh)}
<h2>Method</h2>
<p class="note">The model averages two neural networks over each player's last 12 games: one on hand-built player features, one that
also runs a GRU (gated recurrent unit) over the game sequence. Both are combined with a box-score prior and the official NBA injury report. It is trained on past seasons only and predicts each game at four
stages: the morning, 3 hours before, 60 minutes before (with the T-60 injury report) and 15 minutes before tip.
Market prices come from DraftKings via ESPN, with the bookmaker margin removed. Odds are only compared against, never fed
to the model. In walk-forward backtests on five seasons (2021-22 to 2025-26) the model matched the opening line on log loss
and stayed about 0.015 behind the closing line.</p>
<p class="note"><b>Decision rule, fixed on 2026-12-06 before any result:</b> the verdict is read at 300 games at the T-60 stage,
whatever it shows. "Level with the market" = the 2 SE band of the model-minus-market log loss covers 0. A 300-game sample can
resolve gaps of about 0.02, not smaller.</p>
</body></html>"""
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(page)


if __name__ == "__main__":
    main()
