"""Final experiments: 30 seeded runs of SA and EA on 10-50 cities.

Both algorithms get the same stopping criterion (50,000 route evaluations
per run).  Seeds are stored in ``results/experiment_results.csv``.

Run from the project root (after run_tuning.py):
    python scripts/run_experiments.py
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tsp_search import plotting  # noqa: E402
from tsp_search.experiments import (LOG_EVERY, run_experiments,  # noqa: E402
                                    summarise)
from tsp_search.problem import load_cities  # noqa: E402

OUT = ROOT / "results"
FIG = OUT / "figures"
SIZES = (10, 20, 30, 40, 50)


def main():
    """Run everything and save tables, histories and figures."""
    FIG.mkdir(parents=True, exist_ok=True)
    parameters = json.loads((OUT / "best_params.json").read_text())
    csv_path = ROOT / "data" / "cities.csv"
    names, coords = load_cities(csv_path)

    results, histories, best_routes = run_experiments(
        csv_path, parameters, SIZES, runs=30, budget=50000)
    summary = summarise(results)

    results.to_csv(OUT / "experiment_results.csv", index=False)
    summary.to_csv(OUT / "summary_by_size.csv", index=False)
    np.savez_compressed(
        OUT / "convergence_histories.npz",
        **{f"{a}_{n}": h for (a, n), h in histories.items()})
    lines = ["algorithm,cities,distance,route"]
    for (algorithm, n_cities), (cost, route) in sorted(best_routes.items()):
        text = " ".join(names[c] for c in route + [route[0]])
        lines.append(f"{algorithm},{n_cities},{cost:.4f},{text}")
    (OUT / "best_routes.csv").write_text("\n".join(lines) + "\n")

    plotting.plot_convergence(histories, LOG_EVERY, 50,
                              FIG / "convergence_50_cities.png")
    plotting.plot_convergence_panels(histories, LOG_EVERY, SIZES,
                                     FIG / "convergence_by_size.png")
    plotting.plot_solution_quality(summary, FIG / "solution_quality.png")
    plotting.plot_runtime(summary, FIG / "runtime_scalability.png")
    plotting.plot_boxplots(results, FIG / "boxplots.png")
    tuning = OUT / "tuning_ea.csv"
    if tuning.exists():
        import pandas as pd
        table = pd.read_csv(tuning)
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
        for ax, parameter in zip(axes, ("population_size", "mutation_rate",
                                        "tournament_size")):
            plotting.plot_tuning(table[table["parameter"] == parameter],
                                 "value", f"EA tuning: {parameter}", ax=ax)
        fig.tight_layout()
        fig.savefig(FIG / "tuning_ea.png", dpi=200)
    cost, route = min(best_routes[("SA", 50)], best_routes[("EA", 50)])
    plotting.plot_route(coords, route, f"Best 50-city route: {cost:.2f}",
                        FIG / "best_route_50_cities.png", names)

    print(summary.round(3).T.to_string())


if __name__ == "__main__":
    main()
