"""Stage 1 - Simulated Annealing (single-solution search) for the TSP.

Simulated Annealing keeps ONE current route.  Each step builds a neighbour
by reversing a random segment of the route (a 2-opt move).  A better
neighbour is always accepted.  A worse neighbour is accepted with the
Metropolis probability ``exp(-difference / temperature)``.

The temperature starts high (worse moves are often accepted, so the search
*explores*) and falls geometrically (``T = T0 * rate ** iteration``), so
later the search mostly accepts improvements and *exploits* what it found.
"""

import math
import random

import numpy as np

from .problem import random_route, reverse_segment, route_distance


def simulated_annealing(matrix, seed, budget=20000, temperature_scale=0.2,
                        cooling_rate=0.9995):
    """Minimise the closed-tour length with simulated annealing.

    Args:
        matrix: Distance matrix of the cities.
        seed: Random seed, so that a run can be repeated exactly.
        budget: Stopping criterion - the number of routes evaluated
            (the initial route counts as one).
        temperature_scale: Initial temperature as a fraction of the mean
            distance between cities.
        cooling_rate: Factor applied to the temperature at every iteration.

    Returns:
        A tuple ``(best_route, best_cost, history)`` where ``history[k]``
        is the best cost found after ``k + 1`` evaluations.
    """
    rng = random.Random(seed)
    n_cities = len(matrix)
    initial_temperature = temperature_scale * float(np.mean(matrix))

    current = random_route(n_cities, rng)
    current_cost = route_distance(current, matrix)
    best, best_cost = current[:], current_cost
    history = [best_cost]

    for iteration in range(budget - 1):
        candidate = reverse_segment(current, rng)
        candidate_cost = route_distance(candidate, matrix)
        difference = candidate_cost - current_cost
        temperature = initial_temperature * cooling_rate ** iteration

        # Metropolis rule: accept better routes, sometimes accept worse ones.
        if difference < 0 or rng.random() < math.exp(
                -difference / max(temperature, 1e-12)):
            current, current_cost = candidate, candidate_cost

        if current_cost < best_cost:
            best, best_cost = current[:], current_cost
        history.append(best_cost)

    return best, best_cost, np.asarray(history)
