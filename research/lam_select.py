"""
Per-fold choice of the prior-ridge lam for a network family, by that fold's VALIDATION season log loss (the test season
never chooses). Candidates: _pl10, _pl30, _pri (lam 100), _pl300. Writes the chosen fold's parts as <family>_plsel.
Usage: python -m research.lam_select hf_w12_pr_wide_avail2
"""
import json
import shutil
import sys

import numpy as np
import pandas as pd

from research.walkforward import PARTS, TEST_SEASONS


def main(fam):
    cands = {"10": f"{fam}_pl10", "30": f"{fam}_pl30", "100": f"{fam}_pri", "300": f"{fam}_pl300"}
    chosen = {}
    folds = TEST_SEASONS + ["2026-27"]
    for test in folds:
        if not any((PARTS / f"{m}_{test}.csv").exists() for m in cands.values()):
            continue
        best = None
        for lam, m in cands.items():
            f = PARTS / f"{m}_{test}.csv"
            if not f.exists():
                continue
            d = pd.read_csv(f)
            v = d[d.split == "val"]
            p = np.clip(v.p_home, 1e-6, 1 - 1e-6)
            l = float(-np.mean(v.home_win * np.log(p) + (1 - v.home_win) * np.log(1 - p)))
            if best is None or l < best[0]:
                best = (l, lam, m)
        chosen[test] = best[1]
        shutil.copy(PARTS / f"{best[2]}_{test}.csv", PARTS / f"{fam}_plsel_{test}.csv")
        info = json.loads((PARTS / f"{best[2]}_{test}.json").read_text())
        info.update({"model": f"{fam}_plsel", "lam_chosen": best[1], "chosen_from": list(cands.values())})
        (PARTS / f"{fam}_plsel_{test}.json").write_text(json.dumps(info, indent=1))
    print(fam, "lam chosen per fold on validation:", chosen)


if __name__ == "__main__":
    main(sys.argv[1])
