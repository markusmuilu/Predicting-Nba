"""
Prepares what the production app needs for the player model, under data/production/:
- player_model.npz and player_model_meta.json: the five seeds' weights as NumPy arrays, and the scaling/temperature;
- player_box.csv.gz: every player-game 2020-21 to 2025-26 from stats.nba.com, with the normalised-name key;
- backtest.json: last season's rows for the portfolio (research/export_portfolio.py).

It also checks that the NumPy forward pass reproduces PyTorch on the 2025-26 games, and that the production feature
code (keyed by name) reproduces the research features (keyed by player id).

Run: python -m research.export_production
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pnba-main" / "src"))
from predict_nba.player import features as prod_features          # noqa: E402
from predict_nba.player.espn import norm_name                     # noqa: E402
from predict_nba.player.model import PlayerModel                  # noqa: E402

from research.config import PROCESSED_DIR, RAW_DIR, SEASONS, TEST_SEASON
from research.live_model import MODEL_DIR, load_ensemble
from research.player_features import player_rows

OUT = Path("data/production")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta, models = load_ensemble()

    # 1. weights
    arrays = {}
    for s, m in zip(meta["seeds"], models):
        for k, v in m.state_dict().items():
            arrays[f"s{s}.{k}"] = v.detach().cpu().numpy()
    np.savez_compressed(OUT / "player_model.npz", **arrays)
    (OUT / "player_model_meta.json").write_text(json.dumps(meta))

    # 2. NumPy against PyTorch on last season's games
    d = np.load(PROCESSED_DIR / "player_dataset_previous.npz")
    games = pd.read_csv(PROCESSED_DIR / "games.csv", dtype={"game_id": str})
    mask = (games.season == TEST_SEASON).to_numpy()
    x, w, c = d["X"][mask], d["W"][mask], d["CTX"][mask]
    with torch.no_grad():
        t = [torch.tensor(a) for a in (x, w, c)]
        p_torch = torch.sigmoid(torch.stack([m(*t) for m in models]).mean(0) / meta["temperature"]).numpy()
    pm = PlayerModel((OUT / "player_model.npz").read_bytes(), (OUT / "player_model_meta.json").read_bytes())
    p_np = pm.p_home(x, w, c)
    print(f"NumPy vs PyTorch on {mask.sum()} games: max difference {np.abs(p_np - p_torch).max():.2e}")

    # 3. history keyed by name
    p = pd.concat([pd.read_csv(RAW_DIR / f"nba_gamelog_P_{s}.csv", dtype={"GAME_ID": str}).assign(season=s) for s in SEASONS])
    p["key"] = p.PLAYER_NAME.map(norm_name)
    cols = ["GAME_ID", "GAME_DATE", "season", "TEAM_ABBREVIATION", "PLAYER_NAME", "key"] + prod_features.BOX
    p[cols].to_csv(OUT / "player_box.csv.gz", index=False, compression="gzip")
    clash = p.groupby("key").PLAYER_ID.nunique()
    print(f"history: {len(p)} player-games, {p.key.nunique()} players; names shared by two players: {list(clash[clash > 1].index)}")

    # 4. production features (by name) against research features (by id)
    research = player_rows(SEASONS).set_index(["PLAYER_NAME", "GAME_ID"])
    prod = prod_features.player_rows(p[cols]).set_index(["PLAYER_NAME", "GAME_ID"])
    common = research.index.intersection(prod.index)
    diff = (research.loc[common, prod_features.PLAYER_FEATURES] - prod.loc[common, prod_features.PLAYER_FEATURES]).abs()
    bad = (diff.max(axis=1) > 1e-6)
    print(f"features compared on {len(common)} player-games: {int(bad.sum())} differ "
          f"(players: {sorted(set(i[0] for i in diff[bad].index))[:10]})")

    # 5. last season for the portfolio
    sys.argv = ["export", str(OUT / "backtest.json")]
    from research.export_portfolio import main as export_last
    export_last()


if __name__ == "__main__":
    main()
