"""
Schedule extras screened on the walk-forward with logistic regression, on top of the best availability variant
(logreg_w12_avail2 columns). Per team and game, from the schedule only (known in advance):
  b2b, 3-in-4 (third game in four nights), 4-in-6, travel km since the previous game, time-zone shift (hours, signed,
  east positive), road-trip length so far, days of rest (already in), venue altitude (Denver 1,609 m, Utah 1,288 m),
  venue latitude.
Game-level inputs are home minus away where it makes sense, plus the venue's altitude and the away team's travel.
Arenas: city coordinates, approximate; the 2020 Orlando bubble (games from 30 Jul 2020) and Toronto's 2020-21 season in
Tampa are handled. Gain = baseline minus variant, pooled over the five test seasons, 95 % interval by game days.
"""
import numpy as np
import pandas as pd

from research.avail_variants import fit_predict
from research.config import PROCESSED_DIR
from research.walkforward import SCALARS, TEST_SEASONS, scalar_table
from research.walkforward_report import boot_ci, ll

# lat, lon, utc offset in standard time, altitude m
ARENA = {
    "ATL": (33.757, -84.396, -5, 320), "BOS": (42.366, -71.062, -5, 5), "BKN": (40.683, -73.975, -5, 10),
    "CHA": (35.225, -80.839, -5, 230), "CHI": (41.881, -87.674, -6, 180), "CLE": (41.496, -81.688, -5, 200),
    "DAL": (32.790, -96.810, -6, 140), "DEN": (39.749, -105.008, -7, 1609), "DET": (42.341, -83.055, -5, 190),
    "GSW": (37.768, -122.388, -8, 5), "HOU": (29.751, -95.362, -6, 15), "IND": (39.764, -86.156, -5, 220),
    "LAC": (34.043, -118.267, -8, 90), "LAL": (34.043, -118.267, -8, 90), "MEM": (35.138, -90.051, -6, 80),
    "MIA": (25.781, -80.188, -5, 2), "MIL": (43.045, -87.917, -6, 190), "MIN": (44.979, -93.276, -6, 260),
    "NOP": (29.949, -90.082, -6, 2), "NOH": (29.949, -90.082, -6, 2), "NYK": (40.751, -73.993, -5, 10),
    "OKC": (35.463, -97.515, -6, 370), "ORL": (28.539, -81.384, -5, 30), "PHI": (39.901, -75.172, -5, 10),
    "PHX": (33.446, -112.071, -7, 330), "POR": (45.532, -122.667, -8, 15), "SAC": (38.580, -121.500, -8, 10),
    "SAS": (29.427, -98.438, -6, 200), "TOR": (43.643, -79.379, -5, 80), "UTA": (40.768, -111.901, -7, 1288),
    "WAS": (38.898, -77.021, -5, 10),
}
BUBBLE = (28.37, -81.55, -5, 30)
TAMPA = (27.943, -82.452, -5, 5)


def venue(row):
    d = row.date
    if "2020-07-30" <= d <= "2020-10-15":
        return BUBBLE
    if row.home == "TOR" and row.season == "2020-21":
        return TAMPA
    return ARENA.get(row.home, (np.nan, np.nan, np.nan, np.nan))


def km(a, b):
    la1, lo1, la2, lo2 = map(np.radians, (a[0], a[1], b[0], b[1]))
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(h))


def schedule_features(games):
    g = games.sort_values(["date", "game_id"]).reset_index(drop=True)
    g["v"] = [venue(r) for r in g.itertuples()]
    rows = []
    for side in ("home", "away"):
        rows.append(pd.DataFrame({"game_id": g.game_id, "date": pd.to_datetime(g.date), "season": g.season,
                                  "team": g[side], "side": side, "v": g.v, "is_home": side == "home"}))
    L = pd.concat(rows).sort_values(["team", "date"]).reset_index(drop=True)
    out = {}
    for team, t in L.groupby("team", sort=False):
        dates = t.date.to_numpy()
        vs = list(t.v)
        seasons = t.season.to_numpy()
        homes = t.is_home.to_numpy()
        trip = 0
        for i in range(len(t)):
            same = i > 0 and seasons[i] == seasons[i - 1]
            prev_v = vs[i - 1] if same else ARENA.get(team, vs[i])     # season opener: from home
            dist = km(prev_v, vs[i]) if np.isfinite(prev_v[0]) and np.isfinite(vs[i][0]) else 0.0
            tz = (vs[i][2] - prev_v[2]) if np.isfinite(prev_v[2]) and np.isfinite(vs[i][2]) else 0.0
            d = dates[i]
            back = lambda n: int(((dates[max(0, i - 5):i] >= d - np.timedelta64(n, "D")) & (seasons[max(0, i - 5):i] == seasons[i])).sum())
            trip = 0 if homes[i] else (trip + 1 if same and not homes[i - 1] else 1)
            out[(t.game_id.iloc[i], team)] = {"km": dist, "tz": tz, "g3in4": float(back(3) >= 2), "g4in6": float(back(5) >= 3),
                                              "b2b": float(back(1) >= 1), "trip": trip}
    f = []
    for r in g.itertuples():
        h, a = out[(r.game_id, r.home)], out[(r.game_id, r.away)]
        f.append({"game_id": r.game_id, "away_km": a["km"] / 1000, "home_km": h["km"] / 1000, "km_diff": (a["km"] - h["km"]) / 1000,
                  "tz_away": a["tz"], "tz_abs_diff": abs(a["tz"]) - abs(h["tz"]),
                  "g3in4_diff": h["g3in4"] - a["g3in4"], "g4in6_diff": h["g4in6"] - a["g4in6"], "trip_away": a["trip"],
                  "altitude": r.v[3] / 1000 if np.isfinite(r.v[3]) else 0.0, "latitude": (r.v[0] - 37) / 10 if np.isfinite(r.v[0]) else 0.0})
    return pd.DataFrame(f)


def main():
    base = scalar_table().dropna(subset=SCALARS).reset_index(drop=True)
    av = pd.read_csv(PROCESSED_DIR / "avail_features.csv.gz", dtype={"game_id": str})
    av = av[av.cutoff == 60].drop(columns=["season", "g"])
    d = base.merge(av, on="game_id", how="left")
    ok = d.a1_home.notna()
    d.loc[ok, "p1_prev"] = (d.a1_home - d.a1_away)[ok] / 100.0
    d.loc[ok, "p3_prev"] = (d.a3_home - d.a3_away)[ok] / 5.0
    d["min_lost"] = (d.min_lost_home - d.min_lost_away).fillna(0)
    d["n_out"] = (d.n_out_home - d.n_out_away).fillna(0)
    sf = schedule_features(base)
    d = d.merge(sf, on="game_id", how="left")
    cols0 = SCALARS + ["min_lost", "n_out"]
    sets = {"travel km": ["away_km", "km_diff"], "time zones": ["tz_away", "tz_abs_diff"], "3-in-4, 4-in-6": ["g3in4_diff", "g4in6_diff"],
            "road trip length": ["trip_away"], "altitude": ["altitude"], "latitude": ["latitude"],
            "all schedule extras": ["away_km", "km_diff", "tz_away", "tz_abs_diff", "g3in4_diff", "g4in6_diff", "trip_away", "altitude", "latitude"]}
    y = d.home_win.to_numpy()
    p0 = fit_predict(d, cols0)
    t = ~np.isnan(p0)
    l0 = ll(y[t], p0[t])
    rng = np.random.default_rng(0)
    print(f"baseline logreg_w12_avail2 columns, pooled {l0.mean():.4f} on {t.sum()} games")
    print("| extra | pooled | gain | interval | seasons > 0 | Dec-Apr gain |\n|---|---|---|---|---|---|")
    mon = pd.to_datetime(d.date).dt.month.to_numpy()[t]
    for name, extra in sets.items():
        p = fit_predict(d, cols0 + extra)
        g = l0 - ll(y[t], p[t])
        lo, hi = boot_ci(g, d.date.to_numpy()[t], rng)
        ss = d.season.to_numpy()[t]
        pos = sum(g[ss == s].mean() > 0 for s in TEST_SEASONS)
        print(f"| {name} | {l0.mean() - g.mean():.4f} | {g.mean():+.4f} | {lo:+.4f} to {hi:+.4f} | {pos}/5 | {g[np.isin(mon, [12, 1, 2, 3, 4])].mean():+.4f} |", flush=True)


if __name__ == "__main__":
    main()
