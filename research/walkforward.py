"""
Walk-forward evaluation of the ratings models against the live main player model.

Folds: each test season from 2021-22 to 2025-26 is predicted by models trained on the seasons
before its validation season (the season just before the test season), from 2012-13 at the
earliest, early-stopped and temperature-fitted on the validation season. The test season is
only ever predicted, once per fold.

Models, all with fixed settings (no search on any fold):

  main_w4, main_w12    the live main player model (Deep Sets over the 23 player features,
                       previous-game roster, research/train.py) trained on the last 4 or 12
                       seasons before validation; settings as chosen in
                       results/player_model_training_previous.json
  hf_w12_pr_wide       research/dl_train.py: hand features + each player's own ratings + the three
                       game-level rating scalars added to the logit
  both_w12_pr_wide     the same plus a GRU (Gated Recurrent Unit) over each player's last 20 games;
                       gru 64, embed 32, dropout 0.2, weight decay 0.01
  logreg_w12           logistic regression on 7 scalars (team Elo difference, player Elo and ridge
                       differences, rest and back-to-back of both teams), C picked on validation

Every network is trained with five seeds; logits are averaged, then one temperature is fitted on
validation.

Known contamination, stated rather than fixed (see the session note): the team Elo, player Elo and
ridge settings and the two dl_train configurations were chosen on 2024-25, which lies after the
test season of the first three folds; and the dl_data input scaling constants were computed on
2012-13..2023-24. Player-rating and main-model feature scaling is recomputed per fold.

Usage:  python -m research.walkforward <model> [--folds 2021-22,...] [--seeds 42,43,44,45,46] [--threads 4]
Writes results/walkforward/parts/<model>_<test season>.csv and <model>_<test season>.json and skips
folds whose part file already exists, so a crashed night can be resumed.
"""

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from research.config import PROCESSED_DIR, RESULTS_DIR

OUT = RESULTS_DIR / "walkforward"
PARTS = OUT / "parts"
TEST_SEASONS = ["2021-22", "2022-23", "2023-24", "2024-25", "2025-26"]
FIRST_TRAIN = 2012
SEEDS = [42, 43, 44, 45, 46]

MAIN_CFG = {"embed_dim": 16, "hidden": 32, "dropout": 0.3, "weight_decay": 1e-4, "antisymmetric": True}
DL_CFG = {
    "hf_w12_pr_wide": {"encoder": "hf", "window": 12, "pr": True, "wide": True, "embed": 16, "hidden": 32, "dropout": 0.1},
    "both_w12_pr_wide": {"encoder": "both", "window": 12, "pr": True, "wide": True, "gru_hidden": 64, "embed": 32,
                         "dropout": 0.2, "wd": 0.01},
}
MODELS = ["main_w4", "main_w12", "hf_w12_pr_wide", "both_w12_pr_wide", "logreg_w12", "main_w12_dist50", "main_w12_dist100",
          "both_w12_pr_wide_dist50", "hf_w12_pr_wide_dist50", "hf_w12_pr_wide_avail", "both_w12_pr_wide_avail", "logreg_w12_avail",
          "hf_w12_pr_wide_avail2", "both_w12_pr_wide_avail2", "logreg_w12_avail2",
          "hf_w12_pr_wide_outonly", "both_w12_pr_wide_outonly", "hf_w12_pr_wide_avail2_wm", "both_w12_pr_wide_avail2_wm",
          "hf_w12_pr_wide_avail2_mg", "both_w12_pr_wide_avail2_mg",
          "hf_w12_pr_wide_avail2_pri", "both_w12_pr_wide_avail2_pri",
          "hf_w12_pr_wide_avail2_prr", "both_w12_pr_wide_avail2_prr"] + \
         [f"{m}_w12_pr_wide_avail2_pl{l}" for m in ("hf", "both") for l in (10, 30, 300)] + \
         ["hf_w12_pr_wide_avail2_plus", "both_w12_pr_wide_avail2_plus", "hf_w12_pr_wide_avail2_pri_plus", "both_w12_pr_wide_avail2_pri_plus"]   # _prr: NBA_PROCESSED_DIR=data/processed_prior_roll (SPM refitted per season)   # _pri: run with NBA_PROCESSED_DIR=data/processed_prior
# outonly: what the live model already does (drop players listed Out before predicting), as the fair baseline for
# availability: listed players with P(plays) < 0.5 get zero expected minutes, nothing else changes.
# avail2 (added after the logreg screen in research/avail_variants.py): also minutes lost and players out
# (home minus away, 0 without a report) as two more game-level inputs (wide layer / logreg columns).
# Availability experiment (brief item 2): official injury report at T-60 (2018-19 on, research/availability.py). For games
# with a report, (1) each listed player's expected minutes in the roster slots are multiplied by his P(plays), and (2) the
# two player-rating scalars are replaced by the availability-adjusted ones (avail_features.csv.gz, a1/a3, same scale,
# correlation 0.98-0.99 with p1_prev/p3_prev). Games without a report are unchanged. Caveat: the P(plays) model was
# fitted on 2019-20..2023-24, so the first folds are mildly contaminated.
AVAIL_CUTOFF = 60
# Distillation experiment (his OK 06 Dec, research only, never in the live model, which follows Decisions: odds are
# compared against, never fed in): training target = a * de-vigged closing probability + (1 - a) * result, for training
# games with a closing line; games without one keep the result. Early stopping, temperature and every score use results.
DISTILL = {"main_w12_dist50": 0.5, "main_w12_dist100": 1.0, "both_w12_pr_wide_dist50": 0.5, "hf_w12_pr_wide_dist50": 0.5}
KEEP_COLS = ["game_id", "date", "season", "home", "away", "home_win"]


def prev_season(s):
    a = int(s[:4]) - 1
    return f"{a}-{str(a + 1)[2:]}"


def train_seasons(val_season, window):
    v = int(val_season[:4])
    return list(range(max(FIRST_TRAIN, v - window), v))


def write_part(model, test, games, split, p, p_raw, info):
    PARTS.mkdir(parents=True, exist_ok=True)
    out = games[KEEP_COLS].copy()
    out["game_id"] = out["game_id"].astype(str)
    out = out.assign(split=split, fold_test=test, p_home=p, p_home_raw=p_raw)
    out.to_csv(PARTS / f"{model}_{test}.csv", index=False)
    (PARTS / f"{model}_{test}.json").write_text(json.dumps(info, indent=1, default=float))
    t = out[out.split == "test"]
    ll = -np.mean(t.home_win * np.log(t.p_home) + (1 - t.home_win) * np.log(1 - t.p_home))
    print(f"{model:18s} test {test}  n={len(t)}  log loss {ll:.4f}  ({info['seconds']} s)", flush=True)
    return ll


# ── live main player model ───────────────────────────────────────────────────────────────────────

class MainData:
    def __init__(self):
        d = np.load(PROCESSED_DIR / "player_dataset_ext_previous.npz")
        self.d = {k: d[k] for k in d.files}
        self.games = pd.read_csv(PROCESSED_DIR / "games_ext.csv", dtype={"game_id": str})
        self.sstart = self.games.season.str[:4].astype(int).to_numpy()
        self.seasons = [str(s) for s in self.d["stat_seasons"]]

    def fold(self, val_season, window):
        tr_years = train_seasons(val_season, window)
        pick = [i for i, s in enumerate(self.seasons) if int(s[:4]) in tr_years]
        n = self.d["stat_n"][pick].sum()
        mu = self.d["stat_sum"][pick].sum(0) / n
        var = (self.d["stat_sumsq"][pick].sum(0) - n * mu ** 2) / (n - 1)
        sd = np.sqrt(np.clip(var, 0, None))
        sd[sd == 0] = 1.0
        prior = float(np.median(np.concatenate([self.d[f"debut_{self.seasons[i]}"] for i in pick])))
        W0 = self.d["W"]
        X = np.where((W0 > 0)[..., None], (self.d["X"] - mu) / sd, 0.0).astype(np.float32)
        W = np.where(self.d["NH"] > 0, max(prior, 0.5), W0).astype(np.float32)
        masks = {"train": np.isin(self.sstart, tr_years),
                 "val": (self.games.season == val_season).to_numpy(),
                 "test": (self.games.season == prev_season_inv(val_season)).to_numpy()}
        return X, W, masks, prior


def prev_season_inv(val_season):
    a = int(val_season[:4]) + 1
    return f"{a}-{str(a + 1)[2:]}"


def closing_prob(games):
    """De-vigged historical closing probability per row of games, NaN where there is none."""
    from research.walkforward_report import market_table
    mk = market_table()
    mk = mk[mk.market_src == "close"]
    return games[["date", "home", "away"]].merge(mk, on=["date", "home", "away"], how="left")["p_market"].to_numpy()


def run_main(window, folds, seeds, name=None, distill=None):
    from research.train import fit_temperature, train_one
    device = torch.device("cpu")
    D = MainData()
    name = name or f"main_w{window}"
    y_train_target = D.d["y"]
    if distill is not None:
        pc = closing_prob(D.games)
        y_train_target = np.where(np.isnan(pc), D.d["y"], distill * pc + (1 - distill) * D.d["y"]).astype(np.float32)
        print(f"{name}: closing line on {np.isfinite(pc).mean():.1%} of games", flush=True)
    for test in folds:
        if (PARTS / f"{name}_{test}.csv").exists():
            print(f"{name} {test}: part exists, skipped", flush=True)
            continue
        t0 = time.time()
        val_season = prev_season(test)
        X, W, m, prior = D.fold(val_season, window)
        T = lambda mask: [torch.tensor(a[mask], device=device) for a in (X, W, D.d["CTX"], D.d["y"])]
        train, val = T(m["train"]), T(m["val"])
        train[3] = torch.tensor(y_train_target[m["train"]], device=device)
        models, runs = [], []
        for s in seeds:
            model, ll, ep = train_one(MAIN_CFG, s, train, val, X.shape[-1], D.d["CTX"].shape[-1], device)
            models.append(model)
            runs.append({"seed": s, "val_log_loss": ll, "best_epoch": ep})
        keep = m["val"] | m["test"]
        x, w, c, y = T(keep)
        with torch.no_grad():
            logits = torch.stack([mm.eval()(x, w, c) for mm in models]).mean(0)
        vpos = torch.tensor(m["val"][keep])
        temp = fit_temperature(logits[vpos], y[vpos])
        games = D.games[keep]
        split = np.where(m["val"][keep], "val", "test")
        info = {"model": name, "test": test, "val_season": val_season, "train_seasons": train_seasons(val_season, window),
                "n_train": int(m["train"].sum()), "cfg": MAIN_CFG, "prior_minutes": prior, "temperature": temp,
                "seeds": runs, "seconds": round(time.time() - t0)}
        write_part(name, test, games, split, torch.sigmoid(logits / temp).numpy(), torch.sigmoid(logits).numpy(), info)


# ── dl_train models ──────────────────────────────────────────────────────────────────────────────

def availability_tables(games):
    """Per dl_games row: adjusted rating diffs (NaN without a report) and the listed players' P(plays) per slot."""
    f = pd.read_csv(PROCESSED_DIR / "avail_features.csv.gz", dtype={"game_id": str})
    # NBA_AVAIL_TEST_CUTOFF (shadow model, late stage; the morning-report test): the games of one season
    # (NBA_AVAIL_TEST_SEASON, default the live season) read another report snapshot; every other season keeps T-60, so
    # with one fold per run (--folds <that season>) the training and validation inputs are unchanged.
    late = os.environ.get("NBA_AVAIL_TEST_CUTOFF")
    live_ids = set(games.game_id[games.season == os.environ.get("NBA_AVAIL_TEST_SEASON", "2026-27")]) if late else set()
    want = lambda cut, gid: np.where(np.isin(gid, list(live_ids)), int(late), AVAIL_CUTOFF) if late else AVAIL_CUTOFF
    f = f[f.cutoff.to_numpy() == want(None, f.game_id.to_numpy())]
    m = games[["game_id"]].merge(f, on="game_id", how="left")
    a1 = (m.a1_home - m.a1_away).to_numpy()
    a3 = (m.a3_home - m.a3_away).to_numpy()
    lst = pd.read_pickle(PROCESSED_DIR / "avail_listed.pkl")
    lst = lst[lst.pidx.notna() & lst.g.notna()]
    lst = lst[lst.cutoff.to_numpy() == want(None, games.game_id.to_numpy()[lst.g.astype(int).to_numpy()])]
    pplay = {(int(r.g), int(r.side), int(r.pidx)): float(r.p_play) for r in lst.itertuples()}
    lost = (m.min_lost_home - m.min_lost_away).fillna(0).to_numpy()
    nout = (m.n_out_home - m.n_out_away).fillna(0).to_numpy()
    return a1, a3, pplay, lost, nout


def apply_availability(D, extra=False, outonly=False, plus=False):
    a1, a3, pplay, lost, nout = availability_tables(D.games)
    if outonly:
        pplay = {k: (0.0 if v < 0.5 else 1.0) for k, v in pplay.items()}
    pidx = np.load(PROCESSED_DIR / f"dl_{D.mode}_pidx.npy")
    exp = D.exp.cpu().numpy()
    n = 0
    for (g, side, p), pp in pplay.items():
        hit = np.where(pidx[g, side] == p)[0]
        if len(hit):
            exp[g, side, hit] = np.maximum(exp[g, side, hit] * pp, 1e-3)
            n += 1
    D.exp = torch.tensor(exp).to(D.exp.device)
    if outonly:
        print(f"availability (Out only): {n} listed roster slots set", flush=True)
        return
    w = D.wide_all.cpu().numpy()
    ok = np.isfinite(a1) & np.isfinite(a3)
    w[ok, 1], w[ok, 2] = a1[ok] / 100.0, a3[ok] / 5.0
    if extra:   # minutes lost in units of 48 (one full player), players out as a count
        w = np.concatenate([w, (lost / 48.0)[:, None], nout[:, None]], 1).astype(np.float32)
    if plus:    # _plus: opponent 3P luck, inexperience difference, top-3 minute share shift (research/extra_wide.py), scaled to sd ~1
        ew = pd.read_csv(PROCESSED_DIR / "extra_wide.csv.gz", dtype={"game_id": str}).set_index("game_id").reindex(D.games.game_id).fillna(0)
        add = np.stack([ew.opp_luck * 5, ew.unc_diff * 10, ew.top3_shift * 10], 1).astype(np.float32)
        w = np.concatenate([w, add], 1).astype(np.float32)
    D.wide_all = torch.tensor(w).to(D.wide_all.device)
    print(f"availability: {n} listed roster slots scaled, rating scalars replaced on {ok.sum()} games", flush=True)


def run_dl(name, folds, seeds, distill=None, avail=False, extra=False, outonly=False, plus=False):
    from research.dl_train import DEVICE, Data, fit_temperature, predict, train_one
    import re
    cfg = DL_CFG[re.sub(r"_pl\d+$", "", name.replace("_plus", "")).replace("_prr", "").replace("_pri", "").replace("_mg", "").replace("_wm", "").replace("_dist50", "").replace("_avail2", "").replace("_avail", "").replace("_outonly", "")]
    if name.endswith("_wm"):    # win AND margin: the margin head is extra supervision (career-session suggestion 6 Dec)
        cfg = dict(cfg, target="wm")
    if name.endswith("_mg"):    # margin only, p = Phi(margin / sigma) (ridge on the margin beat logreg by +0.0009, 4/5)
        cfg = dict(cfg, target="margin")
    D = None
    for test in folds:
        if (PARTS / f"{name}_{test}.csv").exists():
            print(f"{name} {test}: part exists, skipped", flush=True)
            continue
        t0 = time.time()
        val_season = prev_season(test)
        if D is None:
            D = Data("previous", val_season, test)
            if avail or outonly:
                apply_availability(D, extra, outonly, plus)
            if distill is not None:     # soft training target; validation, temperature and scores keep D.y
                pc = closing_prob(D.games)
                y = D.y.cpu().numpy()
                D.y_train = torch.tensor(np.where(np.isnan(pc), y, distill * pc + (1 - distill) * y).astype(np.float32)).to(DEVICE)
        else:
            D.set_fold(val_season, test)
        models, runs = [], []
        # NBA_MODEL_STORE (shadow model): train a fold once, save the seed models, and later runs only predict. The
        # training seasons end with the validation season, so new games of the test season never change the weights.
        store = os.environ.get("NBA_MODEL_STORE")
        sf = Path(store) / f"{name}_{test}.pt" if store else None
        if sf is not None and sf.exists():
            blob = torch.load(sf, map_location=DEVICE, weights_only=False)
            models, runs = blob["models"], blob["runs"]
            for mm in models:
                mm.to(DEVICE)
            print(f"  {name} {test}: {len(models)} saved seed models loaded from {sf}", flush=True)
        else:
            for s in seeds:
                model, ll, ep = train_one(D, cfg, s)
                models.append(model)
                runs.append({"seed": s, "val_log_loss": ll, "best_epoch": ep, "seconds": round(time.time() - t0)})
                print(f"  {name} {test} seed {s}: val {ll:.4f} epoch {ep} ({round(time.time() - t0)} s)", flush=True)
            if sf is not None:
                sf.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"models": [mm.cpu() for mm in models], "runs": runs}, sf)
                for mm in models:
                    mm.to(DEVICE)
        idx = np.where(D.val | D.test)[0]
        with torch.no_grad():
            logits = torch.stack([predict(mm, D, idx) for mm in models]).mean(0)
        vpos = torch.as_tensor(D.val[idx])
        temp = fit_temperature(logits[vpos], D.y[torch.as_tensor(idx)][vpos])
        games = D.games.iloc[idx]
        split = np.where(D.val[idx], "val", "test")
        info = {"model": name, "test": test, "val_season": val_season, "cfg": cfg,
                "n_train": int(D.train_mask(cfg["window"]).sum()), "temperature": temp, "seeds": runs,
                "seconds": round(time.time() - t0)}
        logits = logits.cpu()
        write_part(name, test, games, split, torch.sigmoid(logits / temp).numpy(), torch.sigmoid(logits).numpy(), info)


# ── 7-scalar logistic regression ─────────────────────────────────────────────────────────────────

SCALARS = ["elo_diff", "p1_prev", "p3_prev", "rest_h", "b2b_h", "rest_a", "b2b_a"]
C_GRID = [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]   # widened 06 Dec: the first run hit both edges


def scalar_table():
    games = pd.read_csv(PROCESSED_DIR / "dl_games.csv", dtype={"game_id": str})
    elo = pd.read_csv(PROCESSED_DIR / "team_elo.csv", dtype={"game_id": str})[["game_id", "elo_home", "elo_away"]]
    rat = pd.read_csv(PROCESSED_DIR / "player_ratings.csv", dtype={"game_id": str})[["game_id", "p1_prev", "p3_prev"]]
    ctx = np.load(PROCESSED_DIR / "dl_previous_ctx.npy")
    df = games[KEEP_COLS].assign(rest_h=ctx[:, 0, 0], b2b_h=ctx[:, 0, 1], rest_a=ctx[:, 1, 0], b2b_a=ctx[:, 1, 1])
    df = df.merge(elo, on="game_id", how="left").merge(rat, on="game_id", how="left")
    df["elo_diff"] = (df.elo_home - df.elo_away) / 100.0
    df["p1_prev"], df["p3_prev"] = df.p1_prev / 100.0, df.p3_prev / 5.0
    df["sstart"] = df.season.str[:4].astype(int)
    return df


def run_logreg(window, folds, avail=False, extra=False):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    df = scalar_table()
    name = f"logreg_w{window}" + ("_avail2" if extra else "_avail" if avail else "")
    cols = list(SCALARS)
    if avail:
        a1, a3, _, lost, nout = availability_tables(df)
        if extra:
            df["min_lost"], df["n_out"] = lost, nout
            cols += ["min_lost", "n_out"]
        ok = np.isfinite(a1) & np.isfinite(a3)
        df.loc[ok, "p1_prev"], df.loc[ok, "p3_prev"] = a1[ok] / 100.0, a3[ok] / 5.0
    for test in folds:
        t0 = time.time()
        val_season = prev_season(test)
        ok = df[cols].notna().all(axis=1).to_numpy()
        tr = df.sstart.isin(train_seasons(val_season, window)).to_numpy() & ok
        va = (df.season == val_season).to_numpy() & ok
        te = (df.season == test).to_numpy() & ok
        sc = StandardScaler().fit(df.loc[tr, cols])
        X = sc.transform(df[cols].fillna(0))
        y = df.home_win.to_numpy()
        best = None
        for C in C_GRID:
            m = LogisticRegression(C=C, max_iter=3000).fit(X[tr], y[tr])
            p = np.clip(m.predict_proba(X[va])[:, 1], 1e-6, 1 - 1e-6)
            ll = -np.mean(y[va] * np.log(p) + (1 - y[va]) * np.log(1 - p))
            if best is None or ll < best[0]:
                best = (ll, C, m)
        ll, C, m = best
        keep = va | te
        p = m.predict_proba(X[keep])[:, 1]
        info = {"model": name, "test": test, "val_season": val_season, "C": C, "val_log_loss": ll,
                "n_train": int(tr.sum()), "coef": dict(zip(cols, m.coef_[0].tolist())), "seconds": round(time.time() - t0)}
        write_part(name, test, df[keep], np.where(va[keep], "val", "test"), p, p, info)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=MODELS)
    ap.add_argument("--folds", default=",".join(TEST_SEASONS))
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    folds, seeds = a.folds.split(","), [int(s) for s in a.seeds.split(",")]
    if a.model in DISTILL and a.model.startswith("main"):
        run_main(12, folds, seeds, name=a.model, distill=DISTILL[a.model])
    elif a.model in DISTILL:
        run_dl(a.model, folds, seeds, distill=DISTILL[a.model])
    elif a.model in ("logreg_w12_avail", "logreg_w12_avail2"):
        run_logreg(12, folds, avail=True, extra=a.model.endswith("2"))
    elif a.model.endswith("_outonly"):
        run_dl(a.model, folds, seeds, outonly=True)
    elif a.model.endswith("_plus"):
        if "_pri" in a.model:
            assert PROCESSED_DIR.name == "processed_prior", "run _pri_plus with NBA_PROCESSED_DIR=data/processed_prior"
        run_dl(a.model, folds, seeds, avail=True, extra=True, plus=True)
    elif a.model.endswith("_avail2_pri") or a.model.endswith("_avail2_prr") or "_avail2_pl" in a.model:
        # _plN: prior ridge with lam N, folder data/processed_prior_lN (lam 100 is _pri, folder processed_prior)
        want = "processed_prior_roll" if a.model.endswith("_prr") else ("processed_prior" if a.model.endswith("_pri") else "processed_prior_l" + a.model.split("_pl")[-1])
        assert PROCESSED_DIR.name == want, f"run this model with NBA_PROCESSED_DIR=data/{want}"
        run_dl(a.model, folds, seeds, avail=True, extra=True)
    elif a.model.endswith("_avail2_wm") or a.model.endswith("_avail2_mg"):
        run_dl(a.model, folds, seeds, avail=True, extra=True)
    elif a.model.endswith("_avail") or a.model.endswith("_avail2"):
        run_dl(a.model, folds, seeds, avail=True, extra=a.model.endswith("2"))
    elif a.model.startswith("main_w"):
        run_main(int(a.model[6:]), folds, seeds)
    elif a.model.startswith("logreg_w"):
        run_logreg(int(a.model[8:]), folds)
    else:
        run_dl(a.model, folds, seeds)


if __name__ == "__main__":
    main()
