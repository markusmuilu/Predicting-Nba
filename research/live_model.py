"""
The PyTorch player model in production: train it once and save it, then predict upcoming games.

Training (`train`): the setting chosen in research (results/player_model_training_previous.json), five seeds, trained on
2020-21 to 2024-25 and early-stopped on 2025-26, then one temperature fitted on 2025-26. The research run kept nothing;
this saves the weights, the feature scaling and the temperature under models/player_model/.

Prediction (`predict`): for each upcoming game the inputs are built exactly as in the "previous" roster mode the model
was trained on. A team's roster is the players who played in its previous game, and each player's features are his row
from that game (computed from his games before it). The one live addition: players ESPN lists as "Out" just before the
prediction are removed from the roster. Day-to-day players stay, since most of them play.

Run:
    python -m research.live_model train
    python -m research.live_model predict 2026-10-20
"""

import json
import sys
import unicodedata
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import torch

from research.config import PROCESSED_DIR, RAW_DIR, RESULTS_DIR, SEASONS, TEST_SEASON, TRAIN_SEASONS, VAL_SEASON
from research.fetch import nba_game_log
from research.model import DeepSetsMatchup
from research.player_features import CONTEXT_FEATURES, MAX_PLAYERS, PLAYER_FEATURES, REST_CAP, load_games, player_rows
from research.train import FINAL_SEEDS, fit_temperature, pick_device, tensors, train_one

MODEL_DIR = Path("models/player_model")
ESPN_INJURIES = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"
ESPN_TO_NBA = {"UTAH": "UTA", "GS": "GSW", "NY": "NYK", "SA": "SAS", "NO": "NOP", "WSH": "WAS"}


def season_of(d):
    start = d.year if d.month >= 7 else d.year - 1
    return f"{start}-{str(start + 1)[2:]}"


def norm_name(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    for suffix in (" jr.", " jr", " sr.", " sr", " iii", " ii", " iv"):
        s = s.removesuffix(suffix)
    return "".join(ch for ch in s if ch.isalnum())


# ---------------------------------------------------------------- training

def scaling():
    """Feature means, standard deviations and the no-history minutes prior, computed as in player_features.build."""
    players = player_rows(SEASONS)
    debut = players[(players.no_history == 1) & players.season.isin(TRAIN_SEASONS)]
    prior = float(debut["MIN"].median())
    train_rows = players.season.isin(TRAIN_SEASONS)
    mu = players.loc[train_rows, PLAYER_FEATURES].mean()
    sd = players.loc[train_rows, PLAYER_FEATURES].std().replace(0, 1)
    return {"mu": mu.to_dict(), "sd": sd.to_dict(), "prior_minutes": prior}


def train():
    d = np.load(PROCESSED_DIR / "player_dataset_previous.npz")
    games = pd.read_csv(PROCESSED_DIR / "games.csv", dtype={"game_id": str})
    fit_mask = games.season.isin(TRAIN_SEASONS + [VAL_SEASON]).to_numpy()
    stop_mask = (games.season == TEST_SEASON).to_numpy()
    cfg = json.loads((RESULTS_DIR / "player_model_training_previous.json").read_text())["chosen"]
    device = pick_device()
    fit, stop = tensors(d, fit_mask, device), tensors(d, stop_mask, device)
    n_feat, n_ctx = d["X"].shape[-1], d["CTX"].shape[-1]

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    runs, logits = [], []
    for s in FINAL_SEEDS:
        m, ll, epoch = train_one(cfg, s, fit, stop, n_feat, n_ctx, device)
        torch.save(m.state_dict(), MODEL_DIR / f"seed_{s}.pt")
        m.eval()
        with torch.no_grad():
            logits.append(m(*stop[:3]))
        runs.append({"seed": s, "stop_log_loss": round(ll, 4), "best_epoch": epoch})
        print(f"seed {s}: log loss {ll:.4f} on {TEST_SEASON}, epoch {epoch}")
    mean_logit = torch.stack(logits).mean(0)
    T = fit_temperature(mean_logit, stop[3])
    meta = {"trained": datetime.now().isoformat(timespec="seconds"), "config": cfg, "seeds": FINAL_SEEDS, "runs": runs,
            "temperature": T, "fit_seasons": TRAIN_SEASONS + [VAL_SEASON], "stop_season": TEST_SEASON,
            "player_features": PLAYER_FEATURES, "context_features": CONTEXT_FEATURES, **scaling()}
    (MODEL_DIR / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"saved {len(FINAL_SEEDS)} seeds, temperature {T:.3f} -> {MODEL_DIR}")


# ---------------------------------------------------------------- prediction

def load_ensemble():
    meta = json.loads((MODEL_DIR / "meta.json").read_text())
    models = []
    for s in meta["seeds"]:
        c = meta["config"]
        m = DeepSetsMatchup(len(meta["player_features"]), len(meta["context_features"]), c["embed_dim"], c["hidden"],
                            c["dropout"], c["antisymmetric"])
        m.load_state_dict(torch.load(MODEL_DIR / f"seed_{s}.pt", map_location="cpu"))
        m.eval()
        models.append(m)
    return meta, models


def espn_out():
    """Players ESPN lists as Out right now: {team: set(normalised names)}, plus the raw list for the log."""
    data = requests.get(ESPN_INJURIES, timeout=30).json()
    out, raw = {}, []
    for team in data.get("injuries", []):
        for item in team.get("injuries", []):
            ath = item.get("athlete", {})
            abbr = ESPN_TO_NBA.get(ath.get("team", {}).get("abbreviation", ""), ath.get("team", {}).get("abbreviation", ""))
            raw.append({"team": abbr, "player": ath.get("displayName"), "status": item.get("status")})
            if item.get("status") == "Out":
                out.setdefault(abbr, set()).add(norm_name(ath.get("displayName", "")))
    return out, raw


def refresh_live_logs(today):
    """Re-download the current season's logs: they grow every day, so the cached file is always stale."""
    live = season_of(today)
    for mode in ("P", "T"):
        p = RAW_DIR / f"nba_gamelog_{mode}_{live}.csv"
        if p.exists():
            p.unlink()
        try:
            nba_game_log(live, mode)
        except Exception as e:  # before the season starts the endpoint can return nothing
            print(f"no {live} {mode} log yet ({e})")
            pd.DataFrame().to_csv(p, index=False)
    return live


def predict(matchups, today=None, out=None):
    """
    matchups: [(home, away)] in NBA abbreviations. Returns one dict per game with P(home win) and what went into it.
    out: {team: set(names)} to remove; None fetches ESPN's list now.
    """
    today = today or date.today()
    live = refresh_live_logs(today)
    seasons = list(dict.fromkeys(SEASONS + [live]))
    seasons = [s for s in seasons if (RAW_DIR / f"nba_gamelog_P_{s}.csv").stat().st_size > 10]
    meta, models = load_ensemble()

    players = player_rows(seasons)
    players["exp_min"] = players["exp_min"].fillna(meta["prior_minutes"])
    mu, sd = pd.Series(meta["mu"]), pd.Series(meta["sd"])
    players[PLAYER_FEATURES] = (players[PLAYER_FEATURES] - mu[PLAYER_FEATURES]) / sd[PLAYER_FEATURES]
    hist = load_games(seasons)
    hist["date"] = pd.to_datetime(hist["date"])
    if out is None:
        out, _ = espn_out()

    def team_inputs(team):
        tg = hist[(hist.home == team) | (hist.away == team)].sort_values("date")
        last = tg.iloc[-1]
        roster = players[(players.GAME_ID == last.game_id) & (players.TEAM_ABBREVIATION == team)].copy()
        roster["key"] = roster.PLAYER_NAME.map(norm_name)
        removed = sorted(roster.loc[roster.key.isin(out.get(team, set())), "PLAYER_NAME"])
        roster = roster[~roster.key.isin(out.get(team, set()))].sort_values("exp_min", ascending=False).head(MAX_PLAYERS)
        x = np.zeros((MAX_PLAYERS, len(PLAYER_FEATURES)), np.float32)
        w = np.zeros(MAX_PLAYERS, np.float32)
        x[: len(roster)] = roster[PLAYER_FEATURES].to_numpy()
        w[: len(roster)] = roster["exp_min"].clip(lower=0.5).to_numpy()
        same_season = tg[tg.season == live]
        rest = (pd.Timestamp(today) - same_season.date.iloc[-1]).days if len(same_season) else None
        ctx = np.array([min(rest, REST_CAP) / REST_CAP if rest is not None else 1.0,
                        1.0 if rest == 1 else 0.0, len(same_season) / 82], np.float32)
        return x, w, ctx, {"roster_from": str(last.date.date()), "players": int(len(roster)), "removed_out": removed}

    rows, X, W, C = [], [], [], []
    for home, away in matchups:
        xh, wh, ch, ih = team_inputs(home)
        xa, wa, ca, ia = team_inputs(away)
        X.append([xh, xa]); W.append([wh, wa]); C.append([ch, ca])
        rows.append({"home": home, "away": away, "home_inputs": ih, "away_inputs": ia})
    with torch.no_grad():
        args = [torch.tensor(np.array(a)) for a in (X, W, C)]
        logit = torch.stack([m(*args) for m in models]).mean(0) / meta["temperature"]
        p = torch.sigmoid(logit).numpy()
    for r, ph in zip(rows, p):
        r["p_home"] = round(float(ph), 4)
    return rows


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train()
    elif sys.argv[1] == "predict":
        day = date.fromisoformat(sys.argv[2])
        sb = requests.get("https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard",
                          params={"dates": day.strftime("%Y%m%d")}, timeout=30).json()
        games = []
        for ev in sb.get("events", []):
            comp = {c["homeAway"]: ESPN_TO_NBA.get(c["team"]["abbreviation"], c["team"]["abbreviation"])
                    for c in ev["competitions"][0]["competitors"]}
            games.append((comp["home"], comp["away"]))
        for r in predict(games, today=day):
            print(r["home"], r["away"], r["p_home"], r["home_inputs"]["removed_out"], r["away_inputs"]["removed_out"])
