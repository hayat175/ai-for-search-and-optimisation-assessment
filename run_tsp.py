"""Solve the TSP for ``cities.csv`` and save the best route found.

Reads the CSV file, searches for a short closed tour, prints the total
distance of the shortest route to the console and writes the sequence of
cities of that route to a text file.

Examples (from the project root):
    python scripts/run_tsp.py
    python scripts/run_tsp.py --algorithm EA --runs 10
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tsp_search.annealing import simulated_annealing  # noqa: E402
from tsp_search.evolutionary import evolutionary_algorithm  # noqa: E402
from tsp_search.problem import (build_distance_matrix,  # noqa: E402
                                is_valid_route, load_cities)

ALGORITHMS = {"SA": simulated_annealing, "EA": evolutionary_algorithm}


def main():
    """Parse arguments, run the search, print and save the best route."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default=str(ROOT / "data" / "cities.csv"))
    parser.add_argument("--algorithm", choices=ALGORITHMS, default="SA")
    parser.add_argument("--runs", type=int, default=30,
                        help="independent runs; the best one is reported")
    parser.add_argument("--budget", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=202650)
    parser.add_argument("--output", default=str(ROOT / "results"
                                                / "best_route.txt"))
    args = parser.parse_args()

    names, coords = load_cities(args.csv)
    matrix = build_distance_matrix(coords)
    print(f"Loaded {len(names)} cities from {args.csv}")

    params = {}
    params_file = ROOT / "results" / "best_params.json"
    if params_file.exists():       # use the tuned settings when available
        params = json.loads(params_file.read_text())[args.algorithm]

    best = None
    for run in range(args.runs):
        route, cost, _ = ALGORITHMS[args.algorithm](
            matrix, args.seed + run, args.budget, **params)
        if best is None or cost < best[1]:
            best = (route, cost, args.seed + run)
    route, cost, seed = best
    assert is_valid_route(route, len(names))

    print(f"Algorithm: {args.algorithm}   runs: {args.runs}   "
          f"best seed: {seed}")
    print(f"Total distance of the shortest route: {cost:.4f}")

    sequence = [names[c] for c in route] + [names[route[0]]]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as handle:
        handle.write(f"Algorithm: {args.algorithm} (best of {args.runs} "
                     f"runs, seed {seed})\n")
        handle.write(f"Total distance: {cost:.4f}\n")
        handle.write("Route (starts and ends at the same city):\n")
        for step, city in enumerate(sequence):
            handle.write(f"{step:2d}. {city}\n")
    print(f"Route written to {output}")


if __name__ == "__main__":
    main()
