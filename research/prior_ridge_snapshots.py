"""
Build data/processed_prior/: a copy of data/processed (symlinks) where the ridge plus-minus is replaced by the
prior-mean ridge (research/prior_ridge.py) with lam 100, the median of the lams the validation seasons chose per fold
in research/prior_ridge_lam.py (fixed by that rule before any network run). Replaced files: snap_p3.npy (pre-game
coefficients), player_ratings.csv (p3_prev and p3_act: previous and actual roster margins; p1 unchanged). The
availability features are then rebuilt in that folder with
  NBA_PROCESSED_DIR=data/processed_prior python -m research.availability_features
and the networks run with the same env var under the model suffix _pri.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

import research.prior_ridge as pr
from research.config import PROCESSED_DIR, ROOT
from research.fetch import nba_game_log
from research.player_ratings import prepare, usable_seasons
from sklearn.linear_model import Ridge

LAM = float(os.environ.get("PRIOR_LAM", "100"))
ROLL = os.environ.get("PRIOR_ROLLING") == "1"     # SPM refitted each season from 2017-18 on (data before it only)
OUT = Path(os.environ.get("PRIOR_OUT_PARENT", ROOT / "data")) / ("processed_prior_roll" if ROLL else ("processed_prior" if LAM == 100 else f"processed_prior_l{int(LAM)}"))


def main():
    OUT.mkdir(exist_ok=True)
    for f in PROCESSED_DIR.iterdir():
        t = OUT / f.name
        if not t.exists() and f.name not in ("snap_p3.npy", "player_ratings.csv", "avail_features.csv.gz"):
            os.symlink(f.resolve(), t)
    seasons = usable_seasons()
    games, rosters, n = prepare(seasons)
    plog = pd.concat([nba_game_log(s, "P") for s in seasons], ignore_index=True)
    plog = plog[plog["MIN"].fillna(0) > 0]
    pr.pid_of = np.array(list(dict.fromkeys(plog["PLAYER_ID"])))
    box = pr.box_arrays(seasons, None)
    S3 = np.load(PROCESSED_DIR / "snap_p3.npy", mmap_mode="r")
    beta17 = np.asarray(S3[int(np.where(games.season == "2016-17")[0].max()) + 1])
    early = plog[plog.SEASON_ID.astype(str).str[-4:].astype(int) <= 2016]
    agg = early.groupby("PLAYER_ID")[pr.STATS + ["MIN"]].sum()
    idx = {p: k for k, p in enumerate(pr.pid_of)}
    agg = agg[agg.MIN >= 1500]
    X = agg[pr.STATS].to_numpy() / agg.MIN.to_numpy()[:, None] * 36
    spm = Ridge(alpha=1.0).fit(X, beta17[[idx[p] for p in agg.index]], sample_weight=agg.MIN.to_numpy())
    low = early.groupby("PLAYER_ID").MIN.sum(); low = low[(low > 100) & (low < 1500)]
    repl = float(np.average(beta17[[idx[p] for p in low.index]], weights=low.to_numpy()))
    snaps, act = [], np.zeros(len(games))
    rolling = pr.rolling_spm(games, plog, S3) if ROLL else None
    if rolling:
        for k, (c, i0, r) in rolling.items():
            print(k, "PTS", round(c[0], 3), "FGA", round(c[1], 3), "FG3M", round(c[3], 3), "repl", round(r, 2))
    prev = pr.run(games, rosters, box, n, spm.coef_, spm.intercept_, repl, set(), lam=LAM, snapshots=snaps, act=act, rolling=rolling)
    np.save(OUT / "snap_p3.npy", np.stack(snaps))
    rat = pd.read_csv(PROCESSED_DIR / "player_ratings.csv", dtype={"game_id": str})
    assert (rat.game_id.values == games.game_id.values).all(), "game order differs"
    rat["p3_prev"] = np.where(np.isnan(prev), act, prev)
    rat["p3_act"] = act
    rat.to_csv(OUT / "player_ratings.csv", index=False)
    print("saved", OUT, np.stack(snaps).shape, "corr with old p3_prev", np.corrcoef(rat.p3_prev, pd.read_csv(PROCESSED_DIR / "player_ratings.csv").p3_prev)[0, 1])


if __name__ == "__main__":
    main()
