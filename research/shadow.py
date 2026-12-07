"""
Shadow model on the box (set up 6 Dec 2026 at Markus's request): the research's best player-value network logs a
prediction for every NBA game about 50 minutes before tip-off, next to the live model, without publishing anything.
Odds are never an input; the ESPN odds logger (box/espn-odds/logger.py) records the prices at the same moments.

Models logged (train window 12 seasons, validation 2025-26; each fold is trained once and its seed models saved in
data/shadow/models, after which a slot only predicts; the GRU models are trained on the PC GPU and copied there):
  hf_prior   hand-feature network, player value from ridge shrunk to the box-score prior, lam 10 (the lam the
             validation season picked for 2026-27), T-60 official injury report as input
  hf_avail2  the same without the prior (for the like-for-like comparison)
  gru_prior / gru_avail2  the GRU (ratings) network, with and without the prior, once its weights are in place
  avg_prior  logit average of hf_prior and gru_prior: the best model of the research (6 Dec)

Two stages, both driven by `tick` (cron every 10 minutes):
  morning  once a day after 06:00 ET: refetch this season's box-score logs, read today's ESPN schedule, append the
           unplayed games to the game table (research/player_features.load_games, NBA_LIVE_SCHEDULE) and rebuild
           Elo, player ratings, the network dataset, rating snapshots and the lam-10 prior ridge.
  slot     at four stages per game (STAGES: early = first tick after the morning build, T-180, T-60 = the main one,
           late = 12-24 min before tip reading the T-15 report snapshot): download today's official injury reports,
           rebuild the availability inputs, predict with the saved models, append one line per game, stage and model
           to data/shadow/predictions.jsonl (git-ignored).
Run: python -m research.shadow tick | morning | slot | status
"""
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytz
import requests

ROOT = Path(__file__).resolve().parents[1]
SH = ROOT / "data" / "shadow"
BASE, PRIOR_PARENT, RES = SH / "processed", SH / "prior", SH / "results"
PRIOR = PRIOR_PARENT / "processed_prior_l10"
SCHED, STATE, LOG = SH / "schedule.csv", SH / "state.json", SH / "predictions.jsonl"
PDF_DIR = ROOT / "data" / "injury_pdf"
PY = str(ROOT / ".venv/bin/python")
ET = pytz.timezone("America/New_York")
SB = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={}"
ABBR = {"GS": "GSW", "NO": "NOP", "NY": "NYK", "SA": "SAS", "UTAH": "UTA", "WSH": "WAS", "PHO": "PHX"}
MODELS = {"hf_prior": ("hf_w12_pr_wide_avail2_pl10", PRIOR), "hf_avail2": ("hf_w12_pr_wide_avail2", BASE),
          "gru_prior": ("both_w12_pr_wide_avail2_pl10", PRIOR), "gru_avail2": ("both_w12_pr_wide_avail2", BASE)}
STORE = SH / "models"     # seed models trained once (GRU on the PC GPU), loaded at every slot: prediction only
NOTIFY = str(Path.home() / "claude-runner/notify.sh")


def log(msg):
    print(f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S}Z {msg}", flush=True)


def env(processed):
    e = dict(os.environ, NBA_LIVE_SEASON="1", NBA_PROCESSED_DIR=str(processed), NBA_RESULTS_DIR=str(RES),
             NBA_LIVE_SCHEDULE=str(SCHED), PRIOR_OUT_PARENT=str(PRIOR_PARENT), PRIOR_LAM="10", OMP_NUM_THREADS="4",
             NBA_MODEL_STORE=str(STORE))
    return e


def run(module, processed, *args, extra=None):
    t = time.time()
    e = env(processed)
    e.update(extra or {})
    r = subprocess.run(["nice", PY, "-m", module, *args], cwd=ROOT, env=e, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"{module} failed: {r.stderr[-600:]}")
    log(f"  {module} {' '.join(args)} ok ({time.time() - t:.0f} s)")


def state():
    return json.loads(STATE.read_text()) if STATE.exists() else {"morning": "", "logged": []}


def today_et():
    return datetime.now(ET).date()


def schedule(day):
    ev = requests.get(SB.format(f"{day:%Y%m%d}"), timeout=30).json().get("events", [])
    rows = []
    for k, e in enumerate(sorted(ev, key=lambda e: e["id"])):
        c = e["competitions"][0]
        t = {x["homeAway"]: ABBR.get(x["team"]["abbreviation"], x["team"]["abbreviation"]) for x in c["competitors"]}
        rows.append({"game_id": f"0022699{k:03d}", "espn_id": e["id"], "date": day.isoformat(), "tip_utc": e["date"],
                     "home": t["home"], "away": t["away"]})
    return pd.DataFrame(rows)


def box_missing(day):
    """Yesterday's finished games (ESPN scoreboard) whose team or player box score is not yet in the fetched logs."""
    prev = day - timedelta(days=1)
    ev = requests.get(SB.format(f"{prev:%Y%m%d}"), timeout=30).json().get("events", [])
    raw = ROOT / "data" / "raw"
    T = pd.read_csv(raw / "nba_gamelog_T_2026-27.csv", dtype={"GAME_ID": str})
    P = pd.read_csv(raw / "nba_gamelog_P_2026-27.csv", dtype={"GAME_ID": str}, usecols=["GAME_ID", "TEAM_ABBREVIATION"])
    T = T[T.GAME_DATE.astype(str).str[:10] == prev.isoformat()]
    miss = []
    for e in ev:
        c = e["competitions"][0]
        if not c["status"]["type"].get("completed"):
            continue
        t = {x["homeAway"]: ABBR.get(x["team"]["abbreviation"], x["team"]["abbreviation"]) for x in c["competitors"]}
        g = T[T.TEAM_ABBREVIATION.isin([t["home"], t["away"]])]
        ok = len(g) == 2 and len(set(g.GAME_ID)) == 1 and (P.GAME_ID == g.GAME_ID.iloc[0]).sum() >= 16
        if not ok:
            miss.append(f"{t['away']}@{t['home']}")
    return miss


def morning():
    SH.mkdir(exist_ok=True)
    BASE.mkdir(parents=True, exist_ok=True)
    PRIOR_PARENT.mkdir(parents=True, exist_ok=True)
    (RES).mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "research/results/ratings_chosen.json", RES / "ratings_chosen.json")
    day = today_et()
    s = schedule(day)
    s.to_csv(SCHED, index=False)
    log(f"morning {day}: {len(s)} games on ESPN")
    raw = ROOT / "data" / "raw"
    for f in ("nba_gamelog_T_2026-27.csv", "nba_gamelog_P_2026-27.csv"):
        (raw / f).unlink(missing_ok=True)
    run("research.fetch_live_logs", BASE)
    # Last night's box scores must be in before predicting: retry (every tick) until 10:00 ET, then go on and flag it.
    miss = box_missing(day)
    st = state()
    if miss and datetime.now(ET).hour < 10:
        log(f"morning {day}: box scores not in yet for {', '.join(miss)}; retrying")
        return
    if miss:
        subprocess.run([NOTIFY, f"NBA shadow: eilisen box scoret puuttuvat yha klo 10 ET ({', '.join(miss)}). Ennustetaan ilman niita, merkitty lokiin."], check=False)
    st["box_missing"] = miss
    STATE.write_text(json.dumps(st))
    if s.empty:
        st["morning"] = day.isoformat()
        STATE.write_text(json.dumps(st))
        return
    for m in ("research.elo", "research.live_ratings"):
        run(m, BASE)
    run("research.dl_data", BASE, "previous")
    run("research.rating_snapshots", BASE)
    shutil.copy(ROOT / "data/processed/injury_reports.csv.gz", BASE / "injury_reports.csv.gz") if not (BASE / "injury_reports.csv.gz").exists() else None
    run("research.live_injuries", BASE)          # base avail_features, needed by the prior build
    run("research.prior_ridge_snapshots", BASE)
    st = state()
    st["morning"] = day.isoformat()
    STATE.write_text(json.dumps(st))


def fetch_pdfs(day):
    """Today's official reports so far (every 15 minutes), 1 request a second, found files kept."""
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    now = datetime.now(ET)
    t = ET.localize(datetime(day.year, day.month, day.day, 0, 0))
    miss = SH / "pdf_missing.txt"
    missing = set(miss.read_text().split()) if miss.exists() else set()
    sess = requests.Session()
    n = 0
    while t <= now:
        name = f"{t:%Y-%m-%d}_{t:%I}_{t:%M}{t:%p}"
        if not (PDF_DIR / f"{name}.pdf").exists() and name not in missing:
            r = sess.get(f"https://ak-static.cms.nba.com/referee/injury/Injury-Report_{name}.pdf", timeout=25,
                         headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/126.0 Safari/537.36"})
            if r.status_code == 200 and len(r.content) > 1000:
                (PDF_DIR / f"{name}.pdf").write_bytes(r.content)
                n += 1
            elif r.status_code in (403, 404) and now - t > timedelta(minutes=40):
                missing.add(name)
            time.sleep(1.0)
        t += timedelta(minutes=15)
    miss.write_text("\n".join(sorted(missing)))
    log(f"  injury reports: {n} new today")


# Stages: (earliest, latest minutes before tip, report snapshot read for the live season). Within a day only the injury
# report changes (box scores arrive overnight), so the stages show how the prediction moves with the report.
STAGES = {"early": (240, 100000, None), "T-180": (170, 192, None), "T-60": (40, 58, None), "late": (12, 24, "15")}


def slot(due, stage="T-60"):
    day = today_et()
    fetch_pdfs(day)
    run("research.live_injuries", BASE)
    run("research.availability_features", PRIOR)
    sg = pd.read_csv(BASE / "injury_snapshot_games.csv")
    out = []
    for key, (model, folder) in MODELS.items():
        if key.startswith("gru") and not (STORE / f"{model}_2026-27.pt").exists():
            continue                  # trained on the PC; skipped until its weights are in data/shadow/models
        part = RES / "walkforward/parts" / f"{model}_2026-27.csv"
        part.unlink(missing_ok=True)
        cut = STAGES[stage][2]
        run("research.walkforward", folder, model, "--folds", "2026-27", "--threads", "4",
            extra={"NBA_AVAIL_TEST_CUTOFF": cut} if cut else None)
        p = pd.read_csv(part, dtype={"game_id": str}).set_index("game_id")
        for g in due.itertuples():
            if g.game_id in p.index:
                out.append({"made_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "stage": stage, "model": key,
                            "espn_id": str(g.espn_id), "date": g.date, "tip_utc": g.tip_utc, "home": g.home, "away": g.away,
                            "p_home": round(float(p.loc[g.game_id, "p_home"]), 4),
                            "box_missing": len(state().get("box_missing", []))})
    # The best research model: logit average of the GRU and hand-feature networks, both with the prior.
    import math
    by = {}
    for r in out:
        by.setdefault(r["espn_id"], {})[r["model"]] = r
    for gid, d in by.items():
        if "hf_prior" in d and "gru_prior" in d:
            z = sum(math.log(d[k]["p_home"] / (1 - d[k]["p_home"])) for k in ("hf_prior", "gru_prior")) / 2
            out.append(dict(d["hf_prior"], model="avg_prior", p_home=round(1 / (1 + math.exp(-z)), 4)))
    av = pd.read_csv(PRIOR / "avail_features.csv.gz", dtype={"game_id": str})
    av = av[av.cutoff == 60].set_index("game_id")
    for r in out:
        gid = due.set_index("espn_id").loc[r["espn_id"], "game_id"] if r["espn_id"] in set(due.espn_id.astype(str)) else None
        r["t60_report"] = bool(gid in av.index and pd.notna(av.loc[gid, "a1_home"])) if gid else False
    with open(LOG, "a") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    st = state()
    st["logged"] = sorted(set(st["logged"]) | {f"{r['espn_id']}:{stage}" for r in out})[-1600:]
    STATE.write_text(json.dumps(st))
    log(f"slot {stage}: logged {len(out)} predictions for {len(due)} games")
    return out


def tick():
    st = state()
    now_et = datetime.now(ET)
    if st["morning"] != today_et().isoformat():
        if now_et.hour >= 6:
            morning()
        return
    if not SCHED.exists():
        return
    s = pd.read_csv(SCHED, dtype={"game_id": str, "espn_id": str})
    if s.empty:
        return
    mins = (pd.to_datetime(s.tip_utc, utc=True) - pd.Timestamp.now(tz="UTC")).dt.total_seconds() / 60
    for stage, (lo, hi, _) in STAGES.items():
        due = s[(mins >= lo) & (mins <= hi) & ~(s.espn_id + ":" + stage).isin(st["logged"])]
        if len(due):
            slot(due, stage)
            st = state()


def status():
    rows = [json.loads(l) for l in LOG.read_text().splitlines()] if LOG.exists() else []
    print(len(rows), "predictions logged;", state())


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "tick"
    try:
        {"tick": tick, "morning": morning, "status": status, "slot": lambda: slot(pd.read_csv(SCHED, dtype={"game_id": str, "espn_id": str}))}[cmd]()
    except Exception as e:
        log(f"FAILED: {type(e).__name__}: {str(e)[:500]}")
        fails = SH / "fails.txt"
        n = int(fails.read_text()) + 1 if fails.exists() else 1
        fails.write_text(str(n))
        if n == 2:
            subprocess.run([NOTIFY, f"NBA shadow: ajo epaonnistui kahdesti ({type(e).__name__}). Loki data/shadow/run.log"], check=False)
        raise
    (SH / "fails.txt").unlink(missing_ok=True)
