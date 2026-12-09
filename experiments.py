"""Repeated, seeded experiments with an equal evaluation budget."""

import time
import warnings

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind

from .annealing import simulated_annealing
from .evolutionary import evolutionary_algorithm
from .problem import (build_distance_matrix, is_valid_route, load_cities)

ALGORITHMS = {"SA": simulated_annealing, "EA": evolutionary_algorithm}

# Tuning and final experiments use different seed ranges, so the final
# results are never produced with the runs used to choose the parameters.
TUNING_SEED_BASE = 1000
FINAL_SEED_BASE = 202600
LOG_EVERY = 50          # convergence histories are stored every 50 evaluations


def run_many(algorithm, matrix, runs, budget, seed_base, **params):
    """Run one algorithm several times with consecutive seeds.

    Args:
        algorithm: ``"SA"`` or ``"EA"``.
        matrix: Distance matrix of the problem instance.
        runs: Number of independent runs.
        budget: Number of route evaluations per run.
        seed_base: Seed of the first run (run ``k`` uses ``seed_base + k``).
        **params: Parameters passed to the algorithm.

    Returns:
        A tuple ``(table, histories, routes)``: a DataFrame with one row per
        run, an array of shape ``(runs, points)`` with the thinned
        best-so-far curves and the list of best routes.
    """
    rows, histories, routes = [], [], []
    for run in range(runs):
        seed = seed_base + run
        start = time.perf_counter()
        route, cost, history = ALGORITHMS[algorithm](
            matrix, seed, budget, **params)
        runtime = time.perf_counter() - start
        if not is_valid_route(route, len(matrix)):
            raise RuntimeError("An invalid route was produced.")
        rows.append({"algorithm": algorithm, "run": run + 1, "seed": seed,
                     "best_distance": cost, "runtime_seconds": runtime})
        histories.append(history[LOG_EVERY - 1::LOG_EVERY])
        routes.append(route)
    return pd.DataFrame(rows), np.array(histories), routes


def run_experiments(csv_path, parameters, sizes=(10, 20, 30, 40, 50),
                    runs=30, budget=50000):
    """Run SA and EA on every problem size.

    The instance with ``n`` cities consists of the first ``n`` rows of the
    CSV file.

    Args:
        csv_path: Path to ``cities.csv``.
        parameters: Dict ``{"SA": {...}, "EA": {...}}`` of algorithm settings.
        sizes: Problem sizes.
        runs: Independent runs per algorithm and size.
        budget: Evaluations per run (identical for both algorithms).

    Returns:
        ``(results, histories, best_routes)``: the table of all runs, a dict
        ``(algorithm, n) -> histories`` and a dict ``(algorithm, n) ->
        (cost, route)`` holding the best route of each cell.
    """
    names, coords = load_cities(csv_path)
    tables, histories, best_routes = [], {}, {}
    for n_cities in sizes:
        matrix = build_distance_matrix(coords[:n_cities])
        for algorithm in ("SA", "EA"):
            table, curves, routes = run_many(
                algorithm, matrix, runs, budget,
                FINAL_SEED_BASE + 100 * n_cities, **parameters[algorithm])
            table.insert(0, "cities", n_cities)
            tables.append(table)
            histories[(algorithm, n_cities)] = curves
            best = int(table["best_distance"].idxmin())
            best_routes[(algorithm, n_cities)] = (
                float(table.loc[best, "best_distance"]), routes[best])
    return pd.concat(tables, ignore_index=True), histories, best_routes


def summarise(results, alpha_comparisons=5):
    """Mean, standard deviation, best, worst, runtime and Welch's t-test.

    Welch's t-test (does not assume equal variances) compares the mean
    route lengths of SA and EA for each size.  The Bonferroni-corrected
    significance level is ``0.05 / alpha_comparisons``.
    """
    rows = []
    for n_cities, group in results.groupby("cities"):
        sa = group[group["algorithm"] == "SA"]
        ea = group[group["algorithm"] == "EA"]
        if sa["best_distance"].std() == 0 and ea["best_distance"].std() == 0 \
                and sa["best_distance"].mean() == ea["best_distance"].mean():
            p_value = 1.0       # identical constant results: no difference
        else:
            with warnings.catch_warnings():    # nearly constant samples
                warnings.simplefilter("ignore")
                p_value = float(ttest_ind(sa["best_distance"],
                                          ea["best_distance"],
                                          equal_var=False).pvalue)
        runtime_p = float(ttest_ind(sa["runtime_seconds"],
                                    ea["runtime_seconds"],
                                    equal_var=False).pvalue)
        row = {"cities": n_cities}
        for label, part in (("SA", sa), ("EA", ea)):
            row[f"{label}_mean"] = part["best_distance"].mean()
            row[f"{label}_std"] = part["best_distance"].std(ddof=1)
            row[f"{label}_best"] = part["best_distance"].min()
            row[f"{label}_worst"] = part["best_distance"].max()
            row[f"{label}_runtime_s"] = part["runtime_seconds"].mean()
        row["SA_better_than_EA_pct"] = 100 * (
            row["EA_mean"] - row["SA_mean"]) / row["EA_mean"]
        row["welch_p_distance"] = p_value
        row["significant_bonferroni"] = p_value < 0.05 / alpha_comparisons
        row["welch_p_runtime"] = runtime_p
        rows.append(row)
    return pd.DataFrame(rows)
