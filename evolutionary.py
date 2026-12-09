"""Stage 2 - Evolutionary Algorithm (population-based search) for the TSP.

A population of routes evolves.  Each new route (child) is made by

1. *tournament selection* of two parents (the shortest of a few random
   routes wins),
2. *order crossover* (OX), which always produces a valid permutation, and
3. *swap mutation* with a small probability.

*Elitism* copies the best route of each generation unchanged into the next,
so the best result found so far cannot be lost.

Ordinary one-point crossover would copy some cities twice and leave others
out, which is not a valid tour; that is why order crossover is used.
"""

import random

import numpy as np

from .problem import random_route, route_distance


def tournament_select(population, costs, tournament_size, rng):
    """Return the shortest route among ``tournament_size`` random ones."""
    contenders = rng.sample(range(len(population)), tournament_size)
    winner = min(contenders, key=lambda index: costs[index])
    return population[winner]


def order_crossover(parent_one, parent_two, rng):
    """Order crossover (OX) of two parent routes.

    A random segment of ``parent_one`` is copied into the child.  The
    remaining positions are filled with the missing cities in the order in
    which they appear in ``parent_two``, so every city occurs exactly once.
    """
    n_cities = len(parent_one)
    left, right = sorted(rng.sample(range(n_cities), 2))
    child = [None] * n_cities
    child[left:right + 1] = parent_one[left:right + 1]
    copied = set(parent_one[left:right + 1])

    remaining = [city for city in parent_two if city not in copied]
    free_positions = [p for p in range(n_cities) if child[p] is None]
    for position, city in zip(free_positions, remaining):
        child[position] = city
    return child


def swap_mutation(route, rng):
    """Return a copy of ``route`` with two random cities exchanged."""
    mutated = route[:]
    first, second = rng.sample(range(len(route)), 2)
    mutated[first], mutated[second] = mutated[second], mutated[first]
    return mutated


def evolutionary_algorithm(matrix, seed, budget=20000, population_size=40,
                           mutation_rate=0.1, tournament_size=3):
    """Minimise the closed-tour length with an evolutionary algorithm.

    Args:
        matrix: Distance matrix of the cities.
        seed: Random seed, so that a run can be repeated exactly.
        budget: Stopping criterion - the number of routes evaluated (the
            same definition as for simulated annealing).
        population_size: Number of routes in the population.
        mutation_rate: Probability that a child is mutated.
        tournament_size: Number of contenders in each tournament.

    Returns:
        A tuple ``(best_route, best_cost, history)`` where ``history[k]``
        is the best cost found after ``k + 1`` evaluations.
    """
    rng = random.Random(seed)
    n_cities = len(matrix)

    population = [random_route(n_cities, rng) for _ in range(population_size)]
    costs = [route_distance(route, matrix) for route in population]
    best_index = int(np.argmin(costs))
    best, best_cost = population[best_index][:], costs[best_index]
    history = list(np.minimum.accumulate(costs))   # best after each one
    evaluations = population_size

    while evaluations < budget:
        elite = population[int(np.argmin(costs))][:]   # elitism
        new_population = [elite]
        new_costs = [min(costs)]

        while len(new_population) < population_size and evaluations < budget:
            parent_one = tournament_select(population, costs,
                                           tournament_size, rng)
            parent_two = tournament_select(population, costs,
                                           tournament_size, rng)
            child = order_crossover(parent_one, parent_two, rng)
            if rng.random() < mutation_rate:
                child = swap_mutation(child, rng)
            child_cost = route_distance(child, matrix)
            evaluations += 1

            if child_cost < best_cost:
                best, best_cost = child[:], child_cost
            history.append(best_cost)
            new_population.append(child)
            new_costs.append(child_cost)

        if len(new_population) == population_size:
            population, costs = new_population, new_costs

    return best, best_cost, np.asarray(history)
