"""
Stacking on the walk-forward parts: a logistic regression over the logit of one or more finished models
plus the rating scalars, fitted per fold on that fold's VALIDATION season predictions only and applied to the
test season. The validation season was also used for early stopping and temperature of the inputs, so the
stack is slightly optimistic on nothing it is scored on: the test season stays untouched.

Usage: python -m research.walkforward_stack <name> <model>[,<model>...] [--scalars]
Writes results/walkforward/parts/<name>_<test>.csv like the other models.
"""

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from research.walkforward import PARTS, SCALARS, TEST_SEASONS, scalar_table

C_GRID = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("models")
    ap.add_argument("--scalars", action="store_true")
    a = ap.parse_args()
    models = a.models.split(",")
    sc = scalar_table().set_index("game_id")
    for test in TEST_SEASONS:
        parts = [pd.read_csv(PARTS / f"{m}_{test}.csv", dtype={"game_id": str}).set_index("game_id") for m in models]
        df = parts[0][["date", "season", "home", "away", "home_win", "split"]].copy()
        for m, p in zip(models, parts):
            df[f"z_{m}"] = logit(p["p_home"])
        cols = [f"z_{m}" for m in models]
        if a.scalars:
            df = df.join(sc[SCALARS])
            cols += SCALARS
        df = df.dropna(subset=cols)
        va, te = (df.split == "val").to_numpy(), (df.split == "test").to_numpy()
        X, y = df[cols].to_numpy(), df.home_win.to_numpy()
        mu, sd = X[va].mean(0), X[va].std(0) + 1e-9
        Xs = (X - mu) / sd
        # C by 5-fold CV inside the validation season (contiguous blocks), so the choice never sees the test season.
        blocks = np.array_split(np.where(va)[0], 5)
        best = None
        for C in C_GRID:
            losses = []
            for b in blocks:
                tr = np.setdiff1d(np.where(va)[0], b)
                m = LogisticRegression(C=C, max_iter=2000).fit(Xs[tr], y[tr])
                p = np.clip(m.predict_proba(Xs[b])[:, 1], 1e-6, 1 - 1e-6)
                losses.append(-np.mean(y[b] * np.log(p) + (1 - y[b]) * np.log(1 - p)))
            if best is None or np.mean(losses) < best[0]:
                best = (np.mean(losses), C)
        m = LogisticRegression(C=best[1], max_iter=2000).fit(Xs[va], y[va])
        p = m.predict_proba(Xs)[:, 1]
        out = df.reset_index()[["game_id", "date", "season", "home", "away", "home_win", "split"]].assign(
            fold_test=test, p_home=p, p_home_raw=p)
        keep = (va | te)
        out[keep].to_csv(PARTS / f"{a.name}_{test}.csv", index=False)
        info = {"model": a.name, "inputs": cols, "C": best[1], "coef": dict(zip(cols, m.coef_[0].tolist())), "seconds": 0}
        (PARTS / f"{a.name}_{test}.json").write_text(json.dumps(info, indent=1))
        t = out[te]
        ll = -np.mean(t.home_win * np.log(t.p_home) + (1 - t.home_win) * np.log(1 - t.p_home))
        print(f"{a.name:22s} test {test} n={len(t)} log loss {ll:.4f} C={best[1]}", flush=True)


if __name__ == "__main__":
    main()
