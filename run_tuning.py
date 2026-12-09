"""Hyper-parameter tuning on the 50-city instance.

Every setting is run 20 times (seeds different from the final experiments)
and the setting with the lowest mean distance is kept.

* SA: all combinations of start temperature and cooling rate.
* EA: one parameter at a time (population size, then mutation rate, then
  tournament size), keeping the best value of the previous step.

Run from the project root:  python scripts/run_tuning.py
"""

import itertools
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tsp_search.experiments import TUNING_SEED_BASE, run_many  # noqa: E402
from tsp_search.problem import build_distance_matrix, load_cities  # noqa: E402

OUT = ROOT / "results"
RUNS = 20
BUDGET = 50000


def main():
    """Tune both algorithms and save the tables and the chosen settings."""
    OUT.mkdir(exist_ok=True)
    _, coords = load_cities(ROOT / "data" / "cities.csv")
    matrix = build_distance_matrix(coords)

    print("Tuning SA ...", flush=True)
    sa_rows = []
    scales = (0.05, 0.1, 0.2, 0.5)
    rates = (0.999, 0.9995, 0.9998, 0.9999, 0.99995, 0.99998)
    for scale, rate in itertools.product(scales, rates):
        table, _, _ = run_many("SA", matrix, RUNS, BUDGET, TUNING_SEED_BASE,
                               temperature_scale=scale, cooling_rate=rate)
        table["temperature_scale"], table["cooling_rate"] = scale, rate
        sa_rows.append(table)
    sa_all = pd.concat(sa_rows)
    sa_all.to_csv(OUT / "tuning_sa.csv", index=False)
    means = sa_all.groupby(["temperature_scale", "cooling_rate"])[
        "best_distance"].mean()
    best_scale, best_rate = (float(v) for v in means.idxmin())
    chosen = {"SA": {"temperature_scale": best_scale,
                     "cooling_rate": best_rate}}
    print("  best SA:", chosen["SA"], round(means.min(), 1), flush=True)

    ea = {"population_size": 40, "mutation_rate": 0.1, "tournament_size": 3}
    ea_rows = []
    grids = (("population_size", (20, 40, 80, 160, 320, 640)),
             ("mutation_rate", (0.05, 0.1, 0.3, 0.6, 0.9)),
             ("tournament_size", (2, 3, 5, 7)))
    for parameter, values in grids:
        print("Tuning EA", parameter, flush=True)
        step = []
        for value in values:
            settings = {**ea, parameter: value}
            table, _, _ = run_many("EA", matrix, RUNS, BUDGET,
                                   TUNING_SEED_BASE, **settings)
            table["parameter"], table["value"] = parameter, value
            step.append(table)
        step = pd.concat(step)
        ea_rows.append(step)
        winner = step.groupby("value")["best_distance"].mean().idxmin()
        ea[parameter] = type(values[0])(winner)
        print("  best", parameter, "=", ea[parameter], flush=True)
        pd.concat(ea_rows).to_csv(OUT / "tuning_ea.csv", index=False)
    chosen["EA"] = ea

    with open(OUT / "best_params.json", "w") as handle:
        json.dump(chosen, handle, indent=2)
    print(json.dumps(chosen, indent=2))


if __name__ == "__main__":
    main()
