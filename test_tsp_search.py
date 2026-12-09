"""Unit tests for the TSP search package (run with ``pytest``)."""

import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tsp_search.annealing import simulated_annealing  # noqa: E402
from tsp_search.evolutionary import (evolutionary_algorithm,  # noqa: E402
                                     order_crossover, swap_mutation)
from tsp_search.problem import (build_distance_matrix,  # noqa: E402
                                is_valid_route, load_cities, random_route,
                                reverse_segment, route_distance)

CSV = Path(__file__).resolve().parents[1] / "data" / "cities.csv"


@pytest.fixture(scope="module")
def matrix():
    _, coords = load_cities(CSV)
    return build_distance_matrix(coords[:12])


def test_dataset_loads():
    names, coords = load_cities(CSV)
    assert len(names) == 50 and coords.shape == (50, 2)


def test_square_route_length():
    import numpy as np
    square = np.array([[0, 0], [0, 1], [1, 1], [1, 0]], float)
    m = build_distance_matrix(square)
    assert route_distance([0, 1, 2, 3], m) == pytest.approx(4.0)
    assert route_distance([0, 2, 1, 3], m) > 4.0


def test_neighbour_and_operators_give_valid_routes():
    rng = random.Random(1)
    for _ in range(300):
        a, b = random_route(20, rng), random_route(20, rng)
        original = a[:]
        assert is_valid_route(reverse_segment(a, rng), 20)
        assert is_valid_route(swap_mutation(a, rng), 20)
        assert is_valid_route(order_crossover(a, b, rng), 20)
        assert a == original          # inputs are never modified


def test_order_crossover_keeps_a_parent_segment():
    rng = random.Random(3)
    a, b = list(range(10)), list(range(9, -1, -1))
    child = order_crossover(a, b, rng)
    assert is_valid_route(child, 10)
    assert any(child[i] == a[i] for i in range(10))


@pytest.mark.parametrize("algorithm", [simulated_annealing,
                                       evolutionary_algorithm])
def test_algorithms_valid_reproducible_and_within_budget(algorithm, matrix):
    first = algorithm(matrix, 5, 2000)
    second = algorithm(matrix, 5, 2000)
    route, cost, history = first
    assert is_valid_route(route, len(matrix))
    assert route == second[0] and cost == second[1]
    assert cost == pytest.approx(route_distance(route, matrix))
    assert len(history) == 2000
    assert all(x >= y for x, y in zip(history, history[1:]))
    assert history[-1] == pytest.approx(cost)


def test_sa_beats_random_route(matrix):
    rng = random.Random(0)
    random_cost = route_distance(random_route(len(matrix), rng), matrix)
    assert simulated_annealing(matrix, 1, 5000)[1] < random_cost
