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
:root{--bg:#f4f6f8;--surface:#dde8f2;--tint:#dde8f2;--ink:#0e1822;--muted:#4a5867;--accent:#2c64a0;--sky:#c9d9e8;--sky-ink:#0e1822;
--sky-muted:#3c5268;--navy:#13202e;--navy-ink:#eef3f8;--navy-muted:#9fb0c2;--navy-surface:#22334a;
--display:"Archivo","Arial Black",system-ui,sans-serif;--body:"Archivo",system-ui,-apple-system,"Segoe UI",sans-serif;
--mono:"IBM Plex Mono",ui-monospace,Menlo,Consolas,monospace;--gutter:24px;--label-col:200px}
*,*::before,*::after{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font-family:var(--body);font-size:17px;line-height:1.6;-webkit-font-smoothing:antialiased}
h1,h2,h3,p{margin:0} a{color:inherit}
.wrap{max-width:1160px;margin:0 auto;padding:0 var(--gutter)}
.field-sky{background:var(--sky);--ink:var(--sky-ink);--muted:var(--sky-muted);color:var(--ink)}
.field-navy{background:var(--navy);color:var(--navy-ink);--ink:var(--navy-ink);--muted:var(--navy-muted);--surface:var(--navy-surface);--accent:#9cc3e6}
.preview{background:var(--ink);color:var(--bg);font-size:14px;font-weight:600;padding:8px 0}
.head{padding:64px 0 76px}
.head-grid{padding-left:calc(var(--label-col) + 48px + var(--gutter))}
.head h1{font-family:var(--display);font-stretch:115%;font-weight:800;font-size:clamp(38px,5.8vw,72px);line-height:.98;letter-spacing:-.025em;max-width:15ch}
.lede{margin-top:24px;max-width:60ch;font-size:20px;line-height:1.5} .lede b{font-weight:700}
.stack-line{margin-top:18px;font-size:15px;color:var(--muted)}
.progress{margin-top:28px;max-width:520px}
.progress-bar{height:10px;border-radius:5px;background:#ffffff80;overflow:hidden;margin-top:6px}
.progress-bar span{display:block;height:100%;background:var(--accent)}
.row{padding:72px 0 84px} .row:not([class*="field-"])+.row:not([class*="field-"]){padding-top:8px}
.row-grid{display:grid;grid-template-columns:var(--label-col) 1fr;gap:0 48px}
.row-head h2{font-family:var(--display);font-stretch:112%;font-weight:800;font-size:26px;line-height:1.1;letter-spacing:-.015em}
.row-note{margin-top:8px;font-size:15px;line-height:1.4;color:var(--muted)}
.row-body{min-width:0}
.note{font-size:15px;color:var(--muted);max-width:64ch;margin-top:16px}
.prose p{max-width:64ch} .prose p+p{margin-top:14px} .prose b{font-weight:700}
.scroll-x{overflow-x:auto}
.scoreboard{width:100%;min-width:660px;border-collapse:collapse;font-variant-numeric:tabular-nums}
.scoreboard th,.scoreboard td{text-align:left;vertical-align:top;padding:14px 16px 14px 0}
.scoreboard thead th{font-weight:500;font-size:14px;color:var(--muted);padding-top:0}
.scoreboard tbody tr{border-top:1px solid var(--surface)}
.scoreboard tbody th{font-weight:700;font-size:18px;white-space:nowrap}
.scoreboard td{font-family:var(--mono);font-weight:500;font-size:24px;line-height:1.15}
.scoreboard .sub{display:block;margin-top:4px;font-family:var(--body);font-weight:400;font-size:13px;color:var(--muted);white-space:nowrap}
.good{color:var(--accent)} .bad{color:var(--ink)} .muted{color:var(--muted)}
.games{width:100%;min-width:640px;border-collapse:collapse;font-size:16px;font-variant-numeric:tabular-nums;margin-bottom:28px}
.games caption{text-align:left;font-family:var(--display);font-stretch:108%;font-weight:700;font-size:19px;padding-bottom:8px}
.games th{text-align:left;font-weight:500;font-size:14px;color:var(--muted);padding:0 14px 8px 0}
.games td{padding:9px 14px 9px 0;vertical-align:top}
.games tbody tr:nth-child(odd) td{background:rgba(255,255,255,.5)}
.games tbody td:first-child{padding-left:10px;border-radius:6px 0 0 6px} .games thead th:first-child{padding-left:10px}
.games tbody td:last-child{border-radius:0 6px 6px 0}
.games .num{font-family:var(--mono);font-weight:500;white-space:nowrap}
.games .mk{display:block;font-family:var(--body);color:var(--muted);font-size:13px}
.live{font-size:12px;font-weight:700;color:var(--accent);margin-left:6px;text-transform:uppercase}
.games .lv{background-clip:padding-box} .games th.lv{color:var(--accent)} .scoreboard .live-row th,.scoreboard .live-row td{color:var(--muted)}
.games .tip{display:block;color:var(--muted);font-size:13px}
.chart svg{display:block;overflow:visible;max-width:820px}
.chart .band{fill:var(--accent);opacity:.16} .chart .line{stroke:var(--accent);stroke-width:2.2;fill:none;stroke-linejoin:round}
.chart .base{stroke:var(--muted);stroke-dasharray:4 3} .chart .axis{font-family:var(--mono);font-size:11px;fill:var(--muted)}
.chart .dot{fill:var(--accent)} .chart .err{stroke:var(--accent);opacity:.5}
.empty{padding:20px 22px;border-radius:8px;background:var(--surface);max-width:64ch}
@media (max-width:860px){:root{--gutter:16px}body{font-size:16px}.row-grid{grid-template-columns:1fr;gap:16px}
.head-grid{padding-left:var(--gutter)}.row{padding:48px 0 56px}.scoreboard td{font-size:20px}}
"""


def pct(p):
    return "" if pd.isna(p) else f"{100 * p:.0f}%"


def diff(v):
    if pd.isna(v):
        return '<span class="muted">-</span>'
    return f'<span class="{"good" if v < 0 else "bad"}">{v:+.3f}</span>'


def scoreboard(x):
    if x is None or x.empty:
        return '<p class="empty">No finished games with prices yet. The first results come in the morning after the first night.</p>'
    rows = []
    # one common set of games for every row: those with a priced prediction at all four stages
    mx = x[x.model == MAIN]
    full = mx.groupby("espn_id").stage.nunique()
    common = set(full[full == len(STAGES)].index)
    x = x[x.espn_id.isin(common)]
    if x.empty:
        return '<p class="empty">No game has a priced prediction at all four stages yet.</p>'
    cand = [(name, x[(x.stage == st) & (x.model == MAIN)], "p_home", "") for st, name in STAGES]
    t60 = x[(x.stage == "T-60") & (x.model == MAIN)]
    cand += [(name, t60[t60[c].notna()], c, " class='live-row'") for c, name in
             (("pm", "Live player model"), ("ps", "Live regression"))]
    for name, z, col, cls in cand:
        if z.empty:
            continue
        y = z.home_win.astype(float).to_numpy()
        lm, lt, lc = ll(y, z[col]), ll(y, z.p_then), ll(y, z.p_close)
        lo = ll(y, z.p_open) if z.p_open.notna().all() else np.full(len(z), np.nan)
        d = lm - lt
        se = d.std() / np.sqrt(len(d)) if len(d) > 1 else np.nan
        hit = ((z[col] > .5) == (y == 1)).mean()
        sub = f"{len(z)} games" + (", made at T-75" if cls else "")
        rows.append(f"<tr{cls}><th scope='row'>{name}<span class='sub'>{sub}</span></th><td>{lm.mean():.3f}</td><td>{lt.mean():.3f}</td>"
                    f"<td>{diff(d.mean())}<span class='sub'>&plusmn; {se:.3f} (1 SE)</span></td><td>{diff((lm - lo).mean())}<span class='sub'>open {lo.mean():.3f}</span></td><td>{diff((lm - lc).mean())}<span class='sub'>close {lc.mean():.3f}</span></td>"
                    f"<td>{hit:.0%}</td></tr>")
    return ("<div class='scroll-x'><table class='scoreboard'><thead><tr><th>Stage</th><th>Model</th><th>Market then</th><th>Model - market</th>"
            "<th>Model - open</th><th>Model - close</th><th>Winner picked</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
            "<p class='note'>Log loss, lower is better. A negative difference means the model beat the market price at that moment. "
            "Open and close are the book's first and last price for the game: the open is earlier than every prediction (it favours the model), "
            "the close is later (it favours the market); only the market-then column is a like-for-like test. "
            f"Every row uses the same {len(common)} games: those with a priced prediction at all four stages. Under about two standard errors, a gap is noise. The two live models (the ones on the portfolio) are made 75 minutes "
            "before tip and compared with the same T-60 market price as the shadow's T-60 stage.</p>")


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
    z = f'<line x1="{pad}" x2="{w - pad}" y1="{Y(0):.1f}" y2="{Y(0):.1f}" class="base"/>' if zero else ""
    return (f'<svg viewBox="0 0 {w} {h}" width="100%" role="img"><polygon points="{band}" class="band"/>{z}'
            f'<polyline points="{line}" class="line"/>'
            f'<text x="{pad}" y="14" class="axis">{ylab}</text>'
            f'<text x="{w - pad}" y="{h - 6}" class="axis" text-anchor="end">{xlab}</text>'
            f'<text x="4" y="{Y(y1) + 4:.1f}" class="axis">{y1:+.3f}</text>'
            f'<text x="4" y="{Y(y0) + 4:.1f}" class="axis">{y0:+.3f}</text></svg>')


def running(x, stage="T-60"):
    """Cumulative mean of (model - market then) log loss over games in tip order, with a 2 SE band."""
    z = x[(x.stage == stage) & (x.model == MAIN)].sort_values("tip_utc")
    if len(z) < 10:
        return f'<p class="empty">The running chart appears after 10 finished games ({len(z)} so far).</p>'
    y = z.home_win.astype(float).to_numpy()
    d = ll(y, z.p_home) - ll(y, z.p_then)
    n = np.arange(1, len(d) + 1)
    m = np.cumsum(d) / n
    sd = np.array([d[:k].std() if k > 1 else 0 for k in n])
    se = sd / np.sqrt(n)
    return ('<figure class="chart" style="margin:0">' + svg_line(n, m, m - 2 * se, m + 2 * se, xlab="games", ylab="model - market log loss, T-60 (below 0 = model better), band 2 SE")
            + '</figure><p class="note">Running mean over all finished games so far. While the band covers 0, the two are statistically level.</p>')


def calibration(x, stage="T-60", min_games=150):
    z = x[(x.stage == stage) & (x.model == MAIN)]
    if len(z) < min_games:
        return f'<p class="empty">The calibration plot appears after {min_games} finished games ({len(z)} so far).</p>'
    b = pd.cut(z.p_home, np.linspace(0, 1, 11))
    g = z.assign(y=z.home_win.astype(float)).groupby(b, observed=True).agg(p=("p_home", "mean"), y=("y", "mean"), n=("y", "size"))
    g = g[g.n >= 5]
    se = np.sqrt(g.y * (1 - g.y) / g.n)
    w, h, pad = 360, 360, 36
    S = lambda v: pad + v * (w - 2 * pad)
    T = lambda v: h - pad - v * (h - 2 * pad)
    pts = "".join(f'<line x1="{S(p):.1f}" x2="{S(p):.1f}" y1="{T(max(0, y - 2 * e)):.1f}" y2="{T(min(1, y + 2 * e)):.1f}" class="err"/>'
                  f'<circle cx="{S(p):.1f}" cy="{T(y):.1f}" r="4" class="dot"/>' for p, y, e in zip(g.p, g.y, se))
    return (f'<figure class="chart" style="margin:0"><svg viewBox="0 0 {w} {h}" width="360" role="img"><line x1="{S(0)}" y1="{T(0)}" x2="{S(1)}" y2="{T(1)}" class="base"/>'
            f'{pts}<text x="{w / 2}" y="{h - 6}" class="axis" text-anchor="middle">predicted home win %</text>'
            f'<text x="6" y="16" class="axis">actual</text></svg></figure>'
            '<p class="note">T-60 predictions in 10 bins (5+ games each), with 2 SE bars. On the diagonal = calibrated.</p>')


SB = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={}"
LEAD = {"T-180": 180, "T-60": 50, "late": 15}   # minutes before tip each stage is made (shadow.STAGES)
ABBR = {"GS": "GSW", "NO": "NOP", "NY": "NYK", "SA": "SAS", "UTAH": "UTA", "WSH": "WAS", "PHO": "PHX"}


def slate():
    """Games on ESPN's scoreboard for today and tomorrow (US dates) that have not finished."""
    import requests
    now = pd.Timestamp.now(tz="UTC")
    us = (now - pd.Timedelta(hours=6)).date()
    rows = []
    for d in (us, us + pd.Timedelta(days=1)):
        try:
            ev = requests.get(SB.format(f"{d:%Y%m%d}"), timeout=20).json().get("events", [])
        except Exception:
            continue
        for e in ev:
            c = e["competitions"][0]
            if c["status"]["type"].get("completed"):
                continue
            t = {x["homeAway"]: ABBR.get(x["team"]["abbreviation"], x["team"]["abbreviation"]) for x in c["competitors"]}
            rows.append({"us_date": d, "espn_id": e["id"], "tip": pd.Timestamp(e["date"]), "home": t["home"], "away": t["away"],
                         "state": c["status"]["type"].get("state")})
    return pd.DataFrame(rows)


def market_now():
    from research.shadow_eval import snapshots
    sn = snapshots()
    return sn.dropna(subset=["p_now"]).sort_values("taken").groupby("espn_id").p_now.last() if len(sn) else pd.Series(dtype=float)


_LIVE = None


def live():
    """(date, home, away) -> (pm, ps, stage) from the public season file the portfolio reads."""
    global _LIVE
    if _LIVE is None:
        import requests
        from research.shadow_eval import SEASON
        try:
            g = requests.get(SEASON, timeout=30).json()["live"]["games"]
            _LIVE = {(r["d"], r["h"], r["a"]): (r.get("pm"), r.get("ps"), r.get("r")) for r in g}
        except Exception:
            _LIVE = {}
    return _LIVE


def live_cells(date, home, away):
    pm, ps, r = live().get((str(date), home, away), (None, None, None))
    tag = "<span class='mk'>early</span>" if r == "early" else ""
    f = lambda v: f"<td class='num lv'>{pct(v)}{tag}</td>" if v is not None else "<td class='muted lv'>-</td>"
    return f(pm) + f(ps)


LIVE_TH = "<th class='lv'>Player</th><th class='lv'>Regression</th>"


def upcoming(sh):
    g = slate()
    if g.empty:
        return '<p class="empty">No games scheduled today or tomorrow.</p>'
    z = sh[sh.model == MAIN]
    mk = market_now()
    hel = lambda t: t.tz_convert("Europe/Helsinki").strftime("%H:%M")
    out, rows, day = [], [], None
    first = g.us_date.min()
    for r in g.sort_values("tip").itertuples():
        d = ("Tonight" if r.us_date == first else "Tomorrow night") + f" <span class='muted'>(US {r.us_date:%a %d %b})</span>"
        if d != day:
            if rows:
                out.append((day, rows))
            day, rows = d, []
        cells = []
        for st, _ in STAGES:
            q = z[(z.espn_id == r.espn_id) & (z.stage == st)]
            if len(q):
                pt = q.p_then.iloc[0]
                mk_ = "" if pd.isna(pt) else f"<span class='mk'>market {pct(pt)}</span>"
                cells.append(f"<td class='num'>{pct(q.p_home.iloc[0])}{mk_}</td>")
            elif r.state != "pre":
                cells.append("<td class='muted'>-</td>")
            else:
                when = "13:00" if st == "early" else hel(r.tip - pd.Timedelta(minutes=LEAD[st]))
                cells.append(f"<td class='muted'>at {when}</td>")
        m = mk.get(r.espn_id, np.nan)
        live = " <span class='live'>live</span>" if r.state == "in" else ""
        rows.append(f"<tr><td><b>{html.escape(r.away)} @ {html.escape(r.home)}</b>{live}<span class='tip'>tip {hel(r.tip)} Helsinki</span></td>"
                    + "".join(cells) + live_cells(r.us_date, r.home, r.away) + f"<td class='num'>{pct(m) if not pd.isna(m) else '-'}</td></tr>")
    out.append((day, rows))
    return "".join(f"<div class='scroll-x'><table class='games'><caption>{d}</caption><thead><tr><th>Game</th>"
                   + "".join(f"<th>{n}</th>" for _, n in STAGES) + LIVE_TH + "<th>Market now</th></tr></thead><tbody>" + "".join(rw)
                   + "</tbody></table></div>" for d, rw in out) + \
        "<p class='note'>Home win probability. Each stage fills in when the model makes it; times are Helsinki; the morning stage runs at 13:00 Helsinki on the game's US date. Player and Regression = the two live models on the portfolio (made 75 minutes before tip; early until then). Market now = the latest logged price, margin removed.</p>"


def games(sh):
    z = sh[sh.model == MAIN].copy()
    z["tip"] = pd.to_datetime(z.tip_utc)
    z = z[z.tip < pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=3)]
    if z.empty:
        return '<p class="empty">No finished games yet.</p>'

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
                m = "" if pd.isna(s.p_then) else f"<span class='mk'>market {pct(s.p_then)}</span>"
                cells.append(f"<td class='num'>{pct(s.p_home)}{m}</td>")
            res = ""
            if "home_win" in g and g.home_win.notna().any():
                res = "home" if g.home_win.dropna().iloc[0] == 1 else "away"
            tip = r0.tip.tz_convert("Europe/Helsinki").strftime("%H:%M")
            rows.append(f"<tr><td><b>{html.escape(r0.away)} @ {html.escape(r0.home)}</b><span class='tip'>tip {tip} Helsinki</span></td>"
                        + "".join(cells) + live_cells(date, r0.home, r0.away) + f"<td>{res}</td></tr>")
        out.append(f"<div class='scroll-x'><table class='games'><caption>{date}</caption><thead><tr><th>Game</th>"
                   + "".join(f"<th>{n}</th>" for _, n in STAGES) + LIVE_TH + "<th>Won</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>")
    return "".join(out) + ("<p class='note'>Home win probability from the model, with the market price at the same moment below it (bookmaker margin removed). Player and Regression = the two live models, made 75 minutes before tip.</p>")


def main():
    sh, x = build()
    if sh is None:
        return
    if x is not None and not x.empty:
        sh = sh.merge(x[["espn_id", "stage", "model", "home_win"]], on=["espn_id", "stage", "model"], how="left")
    n = 0 if x is None or x.empty else int((x[x.model == MAIN].groupby("espn_id").stage.nunique() == len(STAGES)).sum())
    now = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M")
    sec = lambda title, note, body, cls="": (f'<section class="row {cls}"><div class="wrap row-grid"><div class="row-head"><h2>{title}</h2>'
                                            f'<p class="row-note">{note}</p></div><div class="row-body">{body}</div></div></section>')
    over = running(x) if x is not None and not x.empty else '<p class="empty">The running chart appears after 10 finished games.</p>'
    cal = calibration(x) if x is not None and not x.empty else '<p class="empty">The calibration plot appears after 150 finished games.</p>'
    method = """<div class="prose"><p>The model averages two neural networks over each player's last 12 games: one on hand-built
player features, one that also runs a GRU (gated recurrent unit) over the game sequence. Both are combined with a box-score prior and
the official NBA injury report. It is trained on past seasons only and predicts each game at four stages: the morning, 3 hours before,
60 minutes before (with the T-60 injury report) and 15 minutes before tip.</p>
<p>The market price is DraftKings' moneyline via ESPN, with the bookmaker margin removed, taken at the moment each prediction is made. (Until 2026-12-08 the morning stage
had no price logged at its own minute and uses the next one, up to 4 hours later, which favours the market.) Odds are only compared against, never fed
to the model. In walk-forward backtests on five seasons (2021-22 to 2025-26) the model matched the opening line on log loss and stayed
about 0.015 behind the closing line.</p>
<p><b>Decision rule, fixed on 2026-12-06 before any result:</b> the verdict is read at 300 games at the T-60 stage, whatever it shows.
"Level with the market" means the two-standard-error band of model minus market covers zero. A 300-game sample can resolve gaps of
about 0.02, not smaller.</p></div>"""
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Shadow model vs the market</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Archivo:wdth,wght@100..125,400..900&family=IBM+Plex+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>{CSS}</style></head><body>
<div class="preview"><div class="wrap">Private preview, tailnet only. Not published.</div></div>
<header class="head field-sky"><div class="wrap head-grid">
<h1>Shadow model vs the market</h1>
<p class="lede">A research model runs in the shadow of the live one. Every prediction is logged before tip-off and scored against
<b>the market price at the same moment</b>, at four stages before each game.</p>
<div class="progress"><div class="stack-line" style="margin:0">{n} of {GOAL} games scored. The stopping point was fixed before the first result.</div>
<div class="progress-bar"><span style="width:{min(100, 100 * n / GOAL):.1f}%"></span></div></div>
<p class="stack-line">Updated {now} Helsinki time</p>
</div></header>
{sec("Scoreboard", "Model against the market price when the prediction was made.", scoreboard(x))}
{sec("Upcoming games", "Tonight and tomorrow night. Predictions appear at each stage.", upcoming(sh))}
{sec("Previous games", "The last seven days, newest first.", games(sh), "field-sky")}
{sec("Over time", "Running gap at T-60, with a two-standard-error band.", over)}
{sec("Calibration", "Do 70% predictions win 70% of the time?", cal)}
{sec("How it works", "Model, data and the rule for reading the result.", method, "field-navy")}
</body></html>"""
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(page)


if __name__ == "__main__":
    main()
